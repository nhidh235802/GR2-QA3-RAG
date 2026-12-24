"""QA3 Evidence-Verified & Iterative RAG System."""

from .retriever import DocumentChunk, BM25Retriever, DenseRetriever, format_passages_for_prompt
from .verifier import VerificationResult, RLSeekVerifier
from .pipeline import QA3RAGSystem, run_qa3_benchmark
from .metrics import evaluate_qa3_run

__all__ = [
    "DocumentChunk",
    "BM25Retriever",
    "DenseRetriever",
    "format_passages_for_prompt",
    "VerificationResult",
    "RLSeekVerifier",
    "QA3RAGSystem",
    "run_qa3_benchmark",
    "evaluate_qa3_run",
]
