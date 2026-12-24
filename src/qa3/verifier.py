"""
RLSeek-based Evidence Verifier for QA3.

Bridges RLSeek (evidence-quoting span-level hallucination detection) with SURE-RAG / VeReaFine
(distinguishing Supported vs. Contradicted vs. Insufficient Evidence to trigger Iterative Retrieval).
"""

import re
from dataclasses import dataclass
from typing import Dict, List

from src.rlseek.prompts import build_chat_messages
from src.rlseek.reward import calculate_quotation_penalty, extract_hallucination_dict
from .models import BaseLLMEngine


_QUOTE_RE = re.compile(r"<quote>\s*(.*?)\s*</quote>", flags=re.DOTALL)

_INSUFFICIENT_KEYWORDS = (
    "missing",
    "not mention",
    "not provide",
    "not state",
    "not specify",
    "no mention",
    "no information",
    "no evidence",
    "neither supported nor refuted",
    "not grounded",
    "does not contain",
    "do not mention",
    "do not specify",
    "lack",
    "insufficient",
)

_CONTRADICTION_KEYWORDS = (
    "contradict",
    "inconsistent",
    "contrary",
    "conflicts with",
    "incorrectly states",
    "opposite",
    "instead of",
)


@dataclass
class VerificationResult:
    is_supported: bool
    status: str  # "supported" | "insufficient" | "contradicted"
    hallucinated_spans: List[str]
    quotes: List[str]
    quote_stats: Dict[str, float]
    reasoning_summary: str
    raw_output: str


def classify_verification_status(raw_cot: str, hallucinated_spans: List[str]) -> str:
    """
    Determine whether detected hallucinations stem from missing evidence ('insufficient' -> retrieve more)
    or direct conflict with retrieved passages ('contradicted' -> revise directly).
    """
    if not hallucinated_spans:
        return "supported"

    low = (raw_cot or "").lower()
    insuff_hits = sum(1 for kw in _INSUFFICIENT_KEYWORDS if kw in low)
    contra_hits = sum(1 for kw in _CONTRADICTION_KEYWORDS if kw in low)

    if contra_hits > insuff_hits and contra_hits > 0:
        return "contradicted"
    # Default when hallucinated spans lack clear contradiction is "insufficient" so Iterative RAG can seek missing facts
    return "insufficient"


class RLSeekVerifier:
    """Runs RLSeek CoT-Seek verification on (question, retrieved_passages, draft_answer)."""

    def __init__(self, engine: BaseLLMEngine, temperature: float = 0.6) -> None:
        self.engine = engine
        self.temperature = temperature

    def verify(self, question: str, formatted_passages: str, draft_answer: str) -> VerificationResult:
        messages = build_chat_messages(
            task_type="QA",
            reference=formatted_passages,
            response=draft_answer,
            question=question,
            mode="cot_seek",
        )
        raw_out = self.engine.generate_chat(
            messages=messages,
            use_verifier_adapter=True,
            max_new_tokens=896,
            temperature=self.temperature,
        )

        halu_spans = extract_hallucination_dict(raw_out)
        if halu_spans is None:
            # Fallback if JSON block was truncated: treat as supported unless explicit error noticed
            halu_spans = []

        quotes = [q.strip() for q in _QUOTE_RE.findall(raw_out) if q.strip()]
        quote_stats = calculate_quotation_penalty(raw_out, formatted_passages)
        status = classify_verification_status(raw_out, halu_spans)

        # Keep concise reasoning lines (excluding final JSON) to guide revision or query reformulation
        reasoning_lines = []
        for line in raw_out.splitlines():
            if "hallucination list" in line or line.strip().startswith("```"):
                continue
            if line.strip():
                reasoning_lines.append(line.strip())
        reasoning_summary = "\n".join(reasoning_lines[-8:])

        return VerificationResult(
            is_supported=(len(halu_spans) == 0),
            status=status,
            hallucinated_spans=halu_spans,
            quotes=quotes,
            quote_stats=quote_stats,
            reasoning_summary=reasoning_summary,
            raw_output=raw_out,
        )
