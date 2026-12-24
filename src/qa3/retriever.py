"""
Retrievers for QA3 experiments:
- `BM25Retriever`: Dependency-free Okapi BM25 retriever (fast, deterministic baseline).
- `DenseRetriever`: Neural dense retriever using `sentence-transformers` (default `BAAI/bge-base-en-v1.5`).
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    title: str
    text: str


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def format_passages_for_prompt(chunks: List[DocumentChunk]) -> str:
    """
    Format retrieved passages identically to RAGTruth-QA (`passage 1:... passage 2:...`)
    so the RLSeek Verifier trained on RAGTruth-QA generalizes seamlessly.
    """
    parts = []
    for idx, ch in enumerate(chunks, start=1):
        header = f"[{ch.title}] " if ch.title else ""
        parts.append(f"passage {idx}:{header}{ch.text.strip()}")
    return "\n".join(parts)


class BM25Retriever:
    """Lightweight Okapi BM25 implementation requiring zero external libraries."""

    def __init__(self, corpus: List[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = list(corpus)
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = []
        self.doc_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}
        self.doc_lens: List[int] = []

        df: Counter = Counter()
        for ch in self.corpus:
            toks = _tokenize(f"{ch.title} {ch.text}")
            self.doc_tokens.append(toks)
            cnt = Counter(toks)
            self.doc_freqs.append(cnt)
            self.doc_lens.append(len(toks))
            for term in cnt:
                df[term] += 1

        n_docs = max(1, len(self.corpus))
        self.avgdl = sum(self.doc_lens) / n_docs if self.corpus else 1.0
        for term, freq in df.items():
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[DocumentChunk]:
        if not self.corpus:
            return []
        q_terms = _tokenize(query)
        exclude = exclude_ids or set()
        scored = []

        for idx, ch in enumerate(self.corpus):
            if ch.doc_id in exclude:
                continue
            dl = self.doc_lens[idx]
            tf_map = self.doc_freqs[idx]
            score = 0.0
            for t in q_terms:
                if t not in tf_map:
                    continue
                tf = tf_map[t]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avgdl))
                score += self.idf.get(t, 0.0) * (tf * (self.k1 + 1.0)) / denom
            scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [self.corpus[idx] for _, idx in scored[:top_k]]


class DenseRetriever:
    """Dense embedding retriever powered by `sentence-transformers` (e.g., `BAAI/bge-base-en-v1.5`)."""

    def __init__(self, corpus: List[DocumentChunk], model_name: str = "BAAI/bge-base-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        self._np = np
        self.corpus = list(corpus)
        self.encoder = SentenceTransformer(model_name)
        texts = [f"{c.title}: {c.text}" if c.title else c.text for c in self.corpus]
        self.embeddings = self.encoder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[DocumentChunk]:
        if not self.corpus:
            return []
        exclude = exclude_ids or set()
        q_emb = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.embeddings @ q_emb
        order = self._np.argsort(-sims)
        results: List[DocumentChunk] = []
        for idx in order:
            ch = self.corpus[int(idx)]
            if ch.doc_id in exclude:
                continue
            results.append(ch)
            if len(results) >= top_k:
                break
        return results
