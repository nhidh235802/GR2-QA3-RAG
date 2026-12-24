"""
Evaluation metrics for QA3 matching all 6 criteria in Progress Report Table 5.2:
1. Answer Correctness (Exact Match & Token F1, SQuAD/HotpotQA standard normalization)
2. Hallucination Rate (% of final answers containing unsupported/hallucinated spans)
3. Faithfulness (% of final answer characters grounded / non-hallucinated)
4. Evidence Attribution (Valid Quote %, Quote LCS Overlap %, Gold Supporting Title Recall %)
5. Retrieval Rounds (Avg number of retrieval rounds & avg number of unique passages read)
6. Latency (Avg end-to-end processing time in seconds)
"""

import re
import string
from collections import Counter
from typing import Any, Dict, List

from src.rlseek.reward import compute_char_overlap, find_start_end_index


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace (HotpotQA official norm)."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc((s or "").lower())))


def extract_short_answer(answer_text: str) -> str:
    """
    If generator outputs `Short Answer: <ans>` at the end (or concise sentence), extract `<ans>`
    for fair Exact Match / Token F1 scoring on multi-hop QA datasets while verifying the full explanation!
    """
    if not answer_text:
        return ""
    m = re.search(r"Short Answer\s*:\s*(.+)", answer_text, flags=re.IGNORECASE)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip()
        return ans.rstrip(".")
    return answer_text.strip()


def compute_em_and_f1(prediction: str, gold_answer: str) -> Dict[str, float]:
    short_pred = extract_short_answer(prediction)
    norm_pred = normalize_answer(short_pred)
    norm_gold = normalize_answer(gold_answer)

    em = 1.0 if norm_pred == norm_gold else 0.0

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    if not pred_tokens and not gold_tokens:
        return {"em": 1.0, "f1": 1.0}
    if not pred_tokens or not gold_tokens:
        return {"em": em, "f1": 0.0}

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return {"em": em, "f1": 0.0}
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return {"em": em, "f1": f1}


def compute_faithfulness_ratio(answer_text: str, hallucinated_spans: List[str]) -> float:
    """Character-level groundedness ratio = 1 - (|hallucinated_chars| / max(1, |answer_chars|))."""
    if not answer_text:
        return 1.0
    if not hallucinated_spans:
        return 1.0
    pred_spans = []
    for sp in hallucinated_spans:
        s, e = find_start_end_index(answer_text, sp, strict=False)
        if (s, e) != (-1, -1):
            pred_spans.append((s, e))
    _, pred_chars, _ = compute_char_overlap([], pred_spans)
    ratio = 1.0 - min(1.0, pred_chars / max(1, len(answer_text)))
    return max(0.0, ratio)


def evaluate_qa3_run(run_records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate all 6 Table 5.2 QA3 evaluation metrics across a benchmark run."""
    n = max(1, len(run_records))
    em_sum = 0.0
    f1_sum = 0.0
    halu_cases = 0
    faith_sum = 0.0
    valid_quote_sum = 0.0
    quote_overlap_sum = 0.0
    supp_recall_sum = 0.0
    supp_count = 0
    rounds_sum = 0.0
    passages_sum = 0.0
    latency_sum = 0.0

    for rec in run_records:
        ans_scores = compute_em_and_f1(rec["final_answer"], rec["gold_answer"])
        em_sum += ans_scores["em"]
        f1_sum += ans_scores["f1"]

        final_halu = rec.get("final_hallucinated_spans", [])
        if len(final_halu) > 0:
            halu_cases += 1
        faith_sum += compute_faithfulness_ratio(rec["final_answer"], final_halu)

        q_stats = rec.get("final_quote_stats", {})
        valid_quote_sum += float(q_stats.get("is_valid_quote_set", 0.0))
        quote_overlap_sum += float(q_stats.get("avg_overlap", 0.0))

        gold_titles = set(t.lower().strip() for t in rec.get("gold_supporting_titles", []) if t)
        if gold_titles:
            supp_count += 1
            ret_titles = set(t.lower().strip() for t in rec.get("retrieved_titles", []) if t)
            supp_recall_sum += len(gold_titles & ret_titles) / len(gold_titles)

        rounds_sum += float(rec.get("retrieval_rounds", 1))
        passages_sum += float(rec.get("num_passages_used", 0))
        latency_sum += float(rec.get("latency_sec", 0.0))

    metrics = {
        "num_questions": len(run_records),
        "answer_em_pct": round(em_sum / n * 100.0, 2),
        "answer_f1_pct": round(f1_sum / n * 100.0, 2),
        "hallucination_rate_pct": round(halu_cases / n * 100.0, 2),
        "faithfulness_pct": round(faith_sum / n * 100.0, 2),
        "evidence_valid_quote_pct": round(valid_quote_sum / n * 100.0, 2),
        "evidence_quote_lcs_overlap_pct": round(quote_overlap_sum / n * 100.0, 2),
        "supporting_passage_recall_pct": round(supp_recall_sum / max(1, supp_count) * 100.0, 2),
        "avg_retrieval_rounds": round(rounds_sum / n, 2),
        "avg_passages_used": round(passages_sum / n, 2),
        "avg_latency_sec": round(latency_sum / n, 2),
    }
    return metrics
