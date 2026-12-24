"""
RLSeek Reward Function & Suffix Automaton LCS Quotation Faithfulness Penalty.

Adapted faithfully from WaldenRUC/RLSeek (`verl/verl/utils/reward_score/ragtruth_grpo.py`)
with bug fixes (missing return statement on malformed list, offline-safe token counting)
and direct wrappers for HuggingFace `trl.GRPOTrainer`.
"""

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple, TypeVar


def count_words_approx_tokens(text: str) -> int:
    """Offline-safe token count estimator (avoids tiktoken network fetch inside Kaggle sandbox)."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def find_start_end_index(string: str, sub_str: str, strict: bool = False) -> Tuple[int, int]:
    """
    Locate predicted hallucinated span `sub_str` inside LLM `string` (case-insensitive,
    with RLSeek's fuzzy 10-char prefix/suffix fallback when strict=False).
    """
    string_low = str(string).lower()
    sub_low = str(sub_str).lower().strip()
    if not sub_low:
        return -1, -1

    start = string_low.find(sub_low)
    if start == -1:
        if len(sub_low) >= 10 and not strict:
            match_length = 10
            prefix_match = string_low.find(sub_low[:match_length])
            suffix_match = string_low.find(sub_low[-match_length:])
            new_start, new_end = prefix_match, suffix_match + match_length

            if (
                prefix_match != -1
                and suffix_match != -1
                and new_end > new_start
                and 0.7 < (new_end - new_start) / len(sub_low) < 1.3
            ):
                return new_start, new_end
            norm_sub = " ".join(sub_low.split())
            norm_str = " ".join(string_low.split())
            norm_start = norm_str.find(norm_sub)
            if norm_start == -1:
                return -1, -1
            # Map back approximately if whitespace-normalized matched
            start_again = string_low.find(norm_sub)
            if start_again != -1:
                return start_again, start_again + len(norm_sub)
            return -1, -1
        return -1, -1
    return start, start + len(sub_low)


def extract_hallucination_dict(text: str) -> Optional[List[str]]:
    """
    Extract `{"hallucination list": [...]}` from model CoT output.
    Returns None if format is invalid or missing.
    """
    if not text:
        return None
    # Match the last occurrence in case the prompt or reasoning mentioned the key earlier
    matches = list(re.finditer(r'\{[^{}]*"hallucination list"\s*:\s*\[[^\[\]]*\][^{}]*\}', text, flags=re.DOTALL))
    if not matches:
        matches = list(re.finditer(r'\{[^{}]*"hallucination list"[^{}]*\}', text, flags=re.DOTALL))
    if not matches:
        return None

    dict_str = matches[-1].group(0)
    parsed = None
    try:
        parsed = json.loads(dict_str)
    except Exception:
        try:
            parsed = ast.literal_eval(dict_str)
        except Exception:
            return None

    if not isinstance(parsed, dict) or "hallucination list" not in parsed:
        return None
    halu_list = parsed["hallucination list"]
    if not isinstance(halu_list, list):
        return None
    return [str(item) for item in halu_list if str(item).strip()]


def compute_char_overlap(
    gold_spans: List[Tuple[int, int]],
    pred_spans: List[Tuple[int, int]],
) -> Tuple[int, int, int]:
    """Return (tp_chars, pred_chars, gold_chars) using character index sets (Appendix E)."""
    gold_union = set()
    for start, end in gold_spans:
        if int(end) > int(start):
            gold_union.update(range(int(start), int(end)))

    pred_union = set()
    for start, end in pred_spans:
        if int(end) > int(start):
            pred_union.update(range(int(start), int(end)))

    tp = len(gold_union.intersection(pred_union))
    return tp, len(pred_union), len(gold_union)


def parse_ground_truth_labels(ground_truth: Any) -> List[Dict[str, Any]]:
    """Accept either a Python list of dicts, JSON string, or Python literal string."""
    if isinstance(ground_truth, list):
        return ground_truth
    if isinstance(ground_truth, str):
        s = ground_truth.strip()
        if not s:
            return []
        try:
            return json.loads(s)
        except Exception:
            return ast.literal_eval(s)
    return []


def calculate_span_f1_reward(
    extracted_halu_list: List[str],
    ground_truth: Any,
    response: str,
    strict_unmatched_zero: bool = True,
) -> float:
    """
    Compute sample-level Span-F1 reward r_span as in RLSeek Equation (1)-(2) and `ragtruth_grpo.py`.
    - Both predicted and ground-truth empty -> reward = 1.0.
    - Otherwise character-level Span-F1.
    - During RL training (`strict_unmatched_zero=True`), if the model invents a hallucination span
      that does not even exist in `response`, RLSeek returns 0 reward to penalize fabricated spans.
    """
    gt_list = parse_ground_truth_labels(ground_truth)
    predict_spans: List[Tuple[int, int]] = []

    for span_text in extracted_halu_list:
        start, end = find_start_end_index(response, span_text, strict=False)
        if (start, end) != (-1, -1):
            predict_spans.append((start, end))
        elif strict_unmatched_zero:
            return 0.0

    gold_spans = [(int(lbl["start"]), int(lbl["end"])) for lbl in gt_list if "start" in lbl and "end" in lbl]

    tp, pred_len, gold_len = compute_char_overlap(gold_spans, predict_spans)
    if pred_len == 0 and gold_len == 0:
        return 1.0
    if pred_len == 0 or gold_len == 0 or tp == 0:
        return 0.0
    precision = tp / pred_len
    recall = tp / gold_len
    return 2.0 * precision * recall / (precision + recall)


T = TypeVar("T", bound=Hashable)


@dataclass
class _State:
    next: Dict[T, int] = field(default_factory=dict)
    link: int = -1
    length: int = 0


class SuffixAutomaton:
    """O(n + m) Suffix Automaton (Weiner, 1973) for Longest Common Substring (RLSeek Section 4.2 / Appendix D)."""

    def __init__(self) -> None:
        self.st: List[_State] = [_State()]
        self.last: int = 0

    def extend(self, c: T) -> None:
        st = self.st
        cur = len(st)
        st.append(_State(length=st[self.last].length + 1))
        p = self.last

        while p != -1 and c not in st[p].next:
            st[p].next[c] = cur
            p = st[p].link

        if p == -1:
            st[cur].link = 0
        else:
            q = st[p].next[c]
            if st[p].length + 1 == st[q].length:
                st[cur].link = q
            else:
                clone = len(st)
                st.append(_State(next=st[q].next.copy(), link=st[q].link, length=st[p].length + 1))
                while p != -1 and st[p].next.get(c) == q:
                    st[p].next[c] = clone
                    p = st[p].link
                st[q].link = st[cur].link = clone

        self.last = cur

    def build(self, s: Sequence[T]) -> None:
        for x in s:
            self.extend(x)

    def lcs_len_with(self, t: Sequence[T]) -> int:
        v = 0
        length = 0
        best = 0
        for x in t:
            if x in self.st[v].next:
                v = self.st[v].next[x]
                length += 1
            else:
                while v != -1 and x not in self.st[v].next:
                    v = self.st[v].link
                if v == -1:
                    v = 0
                    length = 0
                    continue
                length = self.st[v].length + 1
                v = self.st[v].next[x]
            if length > best:
                best = length
        return best


def longest_common_substring(a: str, b: str) -> int:
    """Compute contiguous character-level Longest Common Substring length in O(|a| + |b|)."""
    if not a or not b:
        return 0
    # Build SAM on the shorter string if only queried once, or build on reference if reused
    if len(a) > len(b):
        a, b = b, a
    sam = SuffixAutomaton()
    sam.build(a)
    return sam.lcs_len_with(b)


_STEP_MISSING_QUOTE_RE = re.compile(
    r"## Step\b(?![\s\S]*?<quote>[\s\S]*?</quote>[\s\S]*?(?=## Step\b|$))"
)
_QUOTE_EXTRACT_RE = re.compile(r"<quote>\s*(.*?)\s*</quote>", flags=re.DOTALL)


def check_step_missing_quote(text: str) -> bool:
    """Return True if there is no `## Step` at all OR any `## Step` lacks a `<quote>...</quote>` tag."""
    if "## Step" not in text:
        return True
    return bool(_STEP_MISSING_QUOTE_RE.search(text))


def calculate_quotation_penalty(solution_str: str, reference: str) -> Dict[str, float]:
    """
    Compute RLSeek's Quotation Faithfulness Penalty r_penalty (Section 3.2 - 3.3):
    - Invalid quotation set (no quotes, empty quote, or any `## Step` missing `<quote>`) -> penalty = 0.5.
    - Valid quotation set -> mean over quotes of (1 - LCS(Q_i, D) / |Q_i|).
    """
    quotes = [m.strip() for m in _QUOTE_EXTRACT_RE.findall(solution_str or "")]
    if len(quotes) == 0 or check_step_missing_quote(solution_str) or any(q == "" for q in quotes):
        return {
            "is_valid_quote_set": 0.0,
            "quote_num": 0.0,
            "quote_char_length": 0.0,
            "quote_tokens": 0.0,
            "avg_overlap": 0.0,
            "penalty": 0.5,
        }

    # Build SAM once on reference source D so multiple quotes run in O(|D| + sum |Q_i|)
    sam = SuffixAutomaton()
    sam.build(reference or "")

    overlaps: List[float] = []
    penalties: List[float] = []
    for q in quotes:
        lcs = sam.lcs_len_with(q)
        overlap_ratio = min(1.0, max(0.0, lcs / len(q)))
        overlaps.append(overlap_ratio)
        penalties.append(1.0 - overlap_ratio)

    n = len(quotes)
    return {
        "is_valid_quote_set": 1.0,
        "quote_num": float(n),
        "quote_char_length": sum(len(q) for q in quotes) / n,
        "quote_tokens": sum(count_words_approx_tokens(q) for q in quotes) / n,
        "avg_overlap": sum(overlaps) / n,
        "penalty": sum(penalties) / n,
    }


def compute_rlseek_score(
    solution_str: str,
    ground_truth: Any,
    response_text: str,
    reference_text: str,
    add_penalty: bool = True,
) -> Dict[str, float]:
    """
    Full RLSeek composite reward:
      - Format failure (missing/malformed JSON `{"hallucination list": [...]}`) -> score = -1.0
      - Otherwise: score = r_span - r_penalty (if add_penalty=True) else r_span
    """
    extracted = extract_hallucination_dict(solution_str)
    if extracted is None:
        return {
            "score": -1.0,
            "span_f1": 0.0,
            "penalty": 0.5 if add_penalty else 0.0,
            "is_valid_quote_set": 0.0,
            "avg_overlap": 0.0,
            "quote_num": 0.0,
            "format_error": 1.0,
        }

    r_span = calculate_span_f1_reward(
        extracted_halu_list=extracted,
        ground_truth=ground_truth,
        response=response_text,
        strict_unmatched_zero=True,
    )

    quote_stats = calculate_quotation_penalty(solution_str, reference_text)
    r_penalty = quote_stats["penalty"] if add_penalty else 0.0

    return {
        "score": float(r_span - r_penalty),
        "span_f1": float(r_span),
        "penalty": float(r_penalty),
        "is_valid_quote_set": quote_stats["is_valid_quote_set"],
        "avg_overlap": quote_stats["avg_overlap"],
        "quote_num": quote_stats["quote_num"],
        "format_error": 0.0,
    }


def _extract_completion_text(completion: Any) -> str:
    """Handle both string completions and conversational message-list completions in TRL GRPOTrainer."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and len(completion) > 0:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def make_trl_reward_funcs(add_penalty: bool = True) -> List[Callable[..., List[float]]]:
    """
    Create reward function(s) compatible with HuggingFace `trl.GRPOTrainer`.

    Dataset columns expected besides `prompt`:
      - `ground_truth`: JSON string of gold hallucination span dicts `[{'start': ..., 'end': ...}, ...]`
      - `response_text`: The LLM response T being verified
      - `reference_text`: The grounding source text D
    """

    def rlseek_composite_reward(
        completions: List[Any],
        ground_truth: List[str],
        response_text: List[str],
        reference_text: List[str],
        **kwargs: Any,
    ) -> List[float]:
        rewards: List[float] = []
        for comp, gt, resp, ref in zip(completions, ground_truth, response_text, reference_text):
            sol = _extract_completion_text(comp)
            res = compute_rlseek_score(
                solution_str=sol,
                ground_truth=gt,
                response_text=resp,
                reference_text=ref,
                add_penalty=add_penalty,
            )
            rewards.append(res["score"])
        return rewards

    rlseek_composite_reward.__name__ = "rlseek_reward" if add_penalty else "grpo_span_f1_reward"
    return [rlseek_composite_reward]
