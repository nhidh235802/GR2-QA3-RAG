"""
Download & normalize multi-hop QA benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue)
into a uniform QA3 evaluation format (`question`, `answer`, `supporting_titles`, `local_corpus`, `shared_corpus`).
"""

import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.qa3.retriever import DocumentChunk


def load_or_download_multihop_samples(
    dataset_name: str = "hotpotqa",
    max_samples: int = 100,
    seed: int = 2024,
) -> Tuple[List[Dict[str, Any]], List[DocumentChunk]]:
    """
    Load multi-hop QA samples from HuggingFace `datasets`:
    - `hotpotqa` -> `hotpotqa/hotpot_qa` (`distractor`, `validation`)
    - `2wikimultihopqa` -> `framolfese/2WikiMultihopQA` (`validation`)
    - `musique` -> `dgslibisey/MuSiQue` (`validation`)
    """
    from datasets import load_dataset

    name = dataset_name.lower().strip()
    if name == "hotpotqa":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    elif name in ("2wikimultihopqa", "2wiki"):
        ds = load_dataset("framolfese/2WikiMultihopQA", split="validation")
    elif name == "musique":
        ds = load_dataset("dgslibisey/MuSiQue", split="validation")
    else:
        raise ValueError(f"Unsupported dataset_name={dataset_name!r}. Choose hotpotqa, 2wikimultihopqa, or musique.")

    indices = [
        i
        for i in range(len(ds))
        if ds[i].get("answerable", True) and str(ds[i].get("answer", "")).strip()
    ]
    rng = random.Random(seed)
    rng.shuffle(indices)
    selected_indices = indices[:max_samples]

    samples: List[Dict[str, Any]] = []
    shared_map: Dict[str, DocumentChunk] = {}

    for idx in selected_indices:
        row = ds[int(idx)]
        qid = str(row.get("id", idx))
        question = str(row["question"])
        answer = str(row["answer"])

        local_corpus: List[DocumentChunk] = []
        supp_titles: List[str] = []

        if "context" in row and isinstance(row["context"], dict) and "title" in row["context"]:
            # HotpotQA / 2WikiMultiHopQA HF format
            titles = row["context"]["title"]
            sent_lists = row["context"]["sentences"]
            for p_i, (title, sents) in enumerate(zip(titles, sent_lists)):
                text = " ".join(s.strip() for s in sents if s.strip())
                doc_id = f"{title}::{hash(text)}"
                chunk = DocumentChunk(doc_id=doc_id, title=str(title), text=text)
                local_corpus.append(chunk)
                shared_map[doc_id] = chunk
            if "supporting_facts" in row and isinstance(row["supporting_facts"], dict):
                supp_titles = sorted(set(str(t) for t in row["supporting_facts"].get("title", [])))
        elif "paragraphs" in row and isinstance(row["paragraphs"], list):
            # MuSiQue format
            for p in row["paragraphs"]:
                title = str(p.get("title", ""))
                text = str(p.get("paragraph_text", ""))
                doc_id = f"{title}::{hash(text)}"
                chunk = DocumentChunk(doc_id=doc_id, title=title, text=text)
                local_corpus.append(chunk)
                shared_map[doc_id] = chunk
                if p.get("is_supporting"):
                    supp_titles.append(title)
            supp_titles = sorted(set(supp_titles))

        samples.append(
            {
                "id": qid,
                "question": question,
                "answer": answer,
                "supporting_titles": supp_titles,
                "local_corpus": local_corpus,
            }
        )

    return samples, list(shared_map.values())
