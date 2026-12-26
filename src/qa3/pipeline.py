"""
QA3 Three-Configuration RAG Pipeline (Progress Report Chapter 5, Table 5.1):
1. `Standard RAG`: Retrieve once -> Generate answer (+ post-hoc verify only for fair Hallucination Rate measurement).
2. `RAG + Verifier`: Retrieve once -> Generate draft -> RLSeek Verify -> Revise/Abstain unsupported claims.
3. `Iterative RAG + Verifier`: Retrieve -> Generate -> RLSeek Verify -> If Insufficient, generate targeted
   follow-up sub-query for missing evidence -> Retrieve additional passages (up to `max_rounds`) -> Regenerate & Verify.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .metrics import evaluate_qa3_run
from .models import BaseLLMEngine
from .retriever import BM25Retriever, DenseRetriever, DocumentChunk, format_passages_for_prompt
from .verifier import RLSeekVerifier, VerificationResult


GENERATOR_PROMPT_TEMPLATE = """You are a factual Question Answering assistant. Answer the question strictly based on the provided passages.
 First write 1-3 concise sentences explaining the answer grounded in the passages, then on a new final line write:
Short Answer: <concise exact entity, date, yes/no, or phrase, or "Insufficient information" if the passages do not contain the answer>

Question: {question}

Passages:
{passages}
"""

REVISION_PROMPT_TEMPLATE = """You are revising a draft answer after an independent evidence-grounding verification check.
Use ONLY facts explicitly supported by the passages and quoted evidence below. Remove or correct every unsupported/hallucinated span.
If the passages still do not contain enough information to answer the question reliably, state what is known and end with:
Short Answer: Insufficient information

Question: {question}

Passages:
{passages}

Previous Draft Answer:
{draft_answer}

Unsupported / Hallucinated Spans Detected:
{hallucinated_spans}

Verifier Analysis & Quoted Evidence:
{verifier_summary}

Write your revised response (1-3 grounded sentences followed by `Short Answer: <concise answer>`):
"""

SUBQUERY_PROMPT_TEMPLATE = """You are helping a multi-hop RAG system find missing evidence.
Based on the original question, what has already been found, and the verifier's report of missing evidence, write ONE concise search query (5 to 15 words) focusing ONLY on the missing fact needed to complete the answer. Do not output explanations—output only the search query text.

Original Question: {question}
Current Draft Answer: {draft_answer}
Unsupported / Missing Spans: {hallucinated_spans}
Verifier Missing-Evidence Analysis:
{verifier_summary}

Search Query:"""


class QA3RAGSystem:
    def __init__(
        self,
        retriever: Any,
        engine: BaseLLMEngine,
        verifier: RLSeekVerifier,
        sufficiency_aware: bool = False,
    ) -> None:
        self.retriever = retriever
        self.engine = engine
        self.verifier = verifier
        self.sufficiency_aware = sufficiency_aware

    def _generate_answer(self, question: str, chunks: List[DocumentChunk]) -> str:
        passages_str = format_passages_for_prompt(chunks)
        prompt = GENERATOR_PROMPT_TEMPLATE.format(question=question, passages=passages_str)
        return self.engine.generate_chat(
            messages=[{"role": "user", "content": prompt}],
            use_verifier_adapter=False,
            max_new_tokens=256,
            temperature=0.1,
        )

    def _revise_answer(
        self,
        question: str,
        chunks: List[DocumentChunk],
        draft_answer: str,
        ver_res: VerificationResult,
    ) -> str:
        passages_str = format_passages_for_prompt(chunks)
        prompt = REVISION_PROMPT_TEMPLATE.format(
            question=question,
            passages=passages_str,
            draft_answer=draft_answer,
            hallucinated_spans=json.dumps(ver_res.hallucinated_spans, ensure_ascii=False),
            verifier_summary=ver_res.reasoning_summary,
        )
        return self.engine.generate_chat(
            messages=[{"role": "user", "content": prompt}],
            use_verifier_adapter=False,
            max_new_tokens=256,
            temperature=0.1,
        )

    def _generate_followup_query(
        self,
        question: str,
        draft_answer: str,
        ver_res: VerificationResult,
    ) -> str:
        prompt = SUBQUERY_PROMPT_TEMPLATE.format(
            question=question,
            draft_answer=draft_answer,
            hallucinated_spans=json.dumps(ver_res.hallucinated_spans, ensure_ascii=False),
            verifier_summary=ver_res.reasoning_summary,
        )
        raw_q = self.engine.generate_chat(
            messages=[{"role": "user", "content": prompt}],
            use_verifier_adapter=False,
            max_new_tokens=48,
            temperature=0.1,
        )
        first_line = raw_q.splitlines()[0].strip().strip('"').strip("'") if raw_q else question
        return first_line or question

    def run_standard_rag(self, question: str, top_k: int = 3, measure_posthoc_halu: bool = True) -> Dict[str, Any]:
        """Configuration 1: Standard single-round RAG (`Retrieve -> Generate`)."""
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=top_k)
        answer = self._generate_answer(question, chunks)
        rag_latency = time.perf_counter() - t0

        # Post-hoc verification is measured ONLY for evaluation metric reporting (does NOT alter answer or latency)
        if measure_posthoc_halu:
            ver = self.verifier.verify(question, format_passages_for_prompt(chunks), answer)
            halu_spans = ver.hallucinated_spans
            q_stats = ver.quote_stats
        else:
            halu_spans = []
            q_stats = {}

        return {
            "config": "standard_rag",
            "question": question,
            "final_answer": answer,
            "final_hallucinated_spans": halu_spans,
            "final_quote_stats": q_stats,
            "retrieval_rounds": 1,
            "num_passages_used": len(chunks),
            "retrieved_titles": [c.title for c in chunks],
            "latency_sec": round(rag_latency, 3),
            "trace": [{"round": 1, "query": question, "draft_answer": answer}],
        }

    def run_rag_with_verifier(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Configuration 2: Single-round RAG + RLSeek Verifier + Evidence-Grounded Revision."""
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, top_k=top_k)
        passages_str = format_passages_for_prompt(chunks)
        draft = self._generate_answer(question, chunks)
        ver1 = self.verifier.verify(question, passages_str, draft)

        trace = [
            {
                "round": 1,
                "query": question,
                "draft_answer": draft,
                "verifier_status": ver1.status,
                "hallucinated_spans": ver1.hallucinated_spans,
                "quotes": ver1.quotes,
            }
        ]

        if ver1.is_supported:
            final_answer = draft
            final_ver = ver1
        else:
            final_answer = self._revise_answer(question, chunks, draft, ver1)
            final_ver = self.verifier.verify(question, passages_str, final_answer)
            trace.append(
                {
                    "round": 1,
                    "action": "revise",
                    "revised_answer": final_answer,
                    "verifier_status": final_ver.status,
                    "hallucinated_spans": final_ver.hallucinated_spans,
                }
            )

        latency = time.perf_counter() - t0
        return {
            "config": "rag_verifier",
            "question": question,
            "final_answer": final_answer,
            "final_hallucinated_spans": final_ver.hallucinated_spans,
            "final_quote_stats": final_ver.quote_stats,
            "retrieval_rounds": 1,
            "num_passages_used": len(chunks),
            "retrieved_titles": [c.title for c in chunks],
            "latency_sec": round(latency, 3),
            "trace": trace,
        }

    def run_iterative_rag_with_verifier(
        self,
        question: str,
        top_k: int = 3,
        per_round_k: int = 2,
        max_rounds: int = 3,
    ) -> Dict[str, Any]:
        """Configuration 3: Proposed QA3 Iterative RAG + RLSeek Verifier."""
        t0 = time.perf_counter()
        chunks: List[DocumentChunk] = self.retriever.retrieve(question, top_k=top_k)
        seen_ids: Set[str] = {c.doc_id for c in chunks}

        current_query = question
        rounds_used = 1
        trace: List[Dict[str, Any]] = []
        final_answer = ""
        final_ver: Optional[VerificationResult] = None

        for r_idx in range(1, max_rounds + 1):
            rounds_used = r_idx
            passages_str = format_passages_for_prompt(chunks)
            draft = self._generate_answer(question, chunks)
            ver = self.verifier.verify(
                question,
                passages_str,
                draft,
                sufficiency_aware=self.sufficiency_aware,
            )

            trace.append(
                {
                    "round": r_idx,
                    "query": current_query,
                    "num_passages": len(chunks),
                    "draft_answer": draft,
                    "verifier_status": ver.status,
                    "is_abstention": ver.is_abstention,
                    "hallucinated_spans": ver.hallucinated_spans,
                    "quotes": ver.quotes,
                }
            )

            if ver.is_supported:
                final_answer = draft
                final_ver = ver
                break

            # If contradicted by already retrieved evidence OR last round reached -> revise without further retrieval
            if ver.status == "contradicted" or r_idx == max_rounds:
                if ver.is_abstention and len(ver.hallucinated_spans) == 0:
                    # Clean abstention with zero hallucinations at final round: keep as-is without extra revision call
                    final_answer = draft
                    final_ver = ver
                else:
                    final_answer = self._revise_answer(question, chunks, draft, ver)
                    final_ver = self.verifier.verify(question, passages_str, final_answer)
                    trace.append(
                        {
                            "round": r_idx,
                            "action": "final_revise",
                            "revised_answer": final_answer,
                            "verifier_status": final_ver.status,
                            "hallucinated_spans": final_ver.hallucinated_spans,
                        }
                    )
                break

            # Status == "insufficient" and more rounds permitted -> formulate targeted sub-query & retrieve more!
            sub_query = self._generate_followup_query(question, draft, ver)
            new_chunks = self.retriever.retrieve(sub_query, top_k=per_round_k, exclude_ids=seen_ids)
            if not new_chunks:
                # No new documents exist -> revise conservatively and stop early
                if ver.is_abstention and len(ver.hallucinated_spans) == 0:
                    final_answer = draft
                    final_ver = ver
                else:
                    final_answer = self._revise_answer(question, chunks, draft, ver)
                    final_ver = self.verifier.verify(question, passages_str, final_answer)
                break

            for nc in new_chunks:
                seen_ids.add(nc.doc_id)
                chunks.append(nc)
            current_query = sub_query

        latency = time.perf_counter() - t0
        assert final_ver is not None
        return {
            "config": "iterative_rag_verifier",
            "question": question,
            "final_answer": final_answer,
            "final_hallucinated_spans": final_ver.hallucinated_spans,
            "final_quote_stats": final_ver.quote_stats,
            "retrieval_rounds": rounds_used,
            "num_passages_used": len(chunks),
            "retrieved_titles": [c.title for c in chunks],
            "latency_sec": round(latency, 3),
            "trace": trace,
        }


def run_qa3_benchmark(
    samples: List[Dict[str, Any]],
    shared_corpus: Optional[List[DocumentChunk]],
    engine: BaseLLMEngine,
    retriever_type: str = "bm25",
    top_k: int = 3,
    per_round_k: int = 2,
    max_rounds: int = 3,
    output_dir: str = "results/qa3",
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[Dict[str, Any]]]]:
    """
    Run all 3 QA3 configurations (`standard_rag`, `rag_verifier`, `iterative_rag_verifier`)
    under identical conditions and save summary metrics + full per-sample error analysis traces.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    verifier = RLSeekVerifier(engine=engine)

    def _build_retriever(corpus: List[DocumentChunk]) -> Any:
        if retriever_type == "dense":
            return DenseRetriever(corpus)
        return BM25Retriever(corpus)

    global_retriever = _build_retriever(shared_corpus) if shared_corpus is not None else None

    logs_by_cfg: Dict[str, List[Dict[str, Any]]] = {
        "standard_rag": [],
        "rag_verifier": [],
        "iterative_rag_verifier": [],
    }

    for idx, item in enumerate(samples, start=1):
        retriever = global_retriever or _build_retriever(item["local_corpus"])
        system = QA3RAGSystem(retriever=retriever, engine=engine, verifier=verifier)

        q = item["question"]
        meta = {
            "id": item["id"],
            "gold_answer": item["answer"],
            "gold_supporting_titles": item.get("supporting_titles", []),
        }

        r_std = {**meta, **system.run_standard_rag(q, top_k=top_k)}
        r_ver = {**meta, **system.run_rag_with_verifier(q, top_k=top_k)}
        r_itr = {
            **meta,
            **system.run_iterative_rag_with_verifier(q, top_k=top_k, per_round_k=per_round_k, max_rounds=max_rounds),
        }

        logs_by_cfg["standard_rag"].append(r_std)
        logs_by_cfg["rag_verifier"].append(r_ver)
        logs_by_cfg["iterative_rag_verifier"].append(r_itr)

        if idx % 10 == 0 or idx == len(samples):
            print(f"[QA3 Benchmark] Completed {idx}/{len(samples)} questions.")

    summary_table: Dict[str, Dict[str, float]] = {}
    for cfg_name, cfg_logs in logs_by_cfg.items():
        summary_table[cfg_name] = evaluate_qa3_run(cfg_logs)
        with (out_path / f"{cfg_name}_traces.jsonl").open("w", encoding="utf-8") as f:
            for row in cfg_logs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_path / "qa3_summary_metrics.json").write_text(
        json.dumps(summary_table, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_table, logs_by_cfg
