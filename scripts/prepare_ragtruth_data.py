"""
Prepare RAGTruth dataset into RLSeek-ready JSONL splits for Kaggle Qwen2.5-7B-Instruct QLoRA training & evaluation.

Reads from `../RAGTruth/dataset/response.jsonl` and `../RAGTruth/dataset/source_info.jsonl`:
1. Filters `quality == "good"` (following RLSeek Section C & RAGTruth official baseline).
2. Builds `reference_text` and `question` cleanly for QA, Summary, and Data2txt.
3. Exports:
   - `data/processed/ragtruth_qa_train_balanced.jsonl`: Balanced pos/neg QA training set (ideal for 7B QLoRA on Kaggle 2x T4!)
   - `data/processed/ragtruth_qa_val.jsonl`: QA validation split (grouped by `source_id` so no data leakage)
   - `data/processed/ragtruth_qa_test.jsonl`: Official 875-sample QA test split (160 Pos + 715 Neg)
   - `data/processed/ragtruth_all_train_balanced.jsonl`: Balanced pos/neg across all 3 tasks (QA + Summary + Data2txt)
   - `data/processed/ragtruth_all_test.jsonl`: Official 2,675-sample full RAGTruth test split
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rlseek.prompts import build_chat_messages


def format_source_fields(source_row: Dict[str, Any]) -> Dict[str, str]:
    task_type = source_row["task_type"]
    src_info = source_row["source_info"]
    if task_type == "QA":
        return {
            "question": str(src_info["question"]),
            "reference_text": str(src_info["passages"]),
        }
    elif task_type == "Summary":
        return {
            "question": "",
            "reference_text": str(src_info),
        }
    else:  # Data2txt
        if isinstance(src_info, (dict, list)):
            ref_str = json.dumps(src_info, ensure_ascii=False, indent=2)
        else:
            ref_str = str(src_info)
        return {
            "question": "",
            "reference_text": ref_str,
        }


def build_record(resp_row: Dict[str, Any], src_row: Dict[str, Any]) -> Dict[str, Any]:
    fields = format_source_fields(src_row)
    task_type = src_row["task_type"]
    labels = sorted(resp_row.get("labels", []), key=lambda x: x.get("start", 0))
    minimal_labels = [
        {
            "start": int(lbl["start"]),
            "end": int(lbl["end"]),
            "text": lbl.get("text", ""),
            "label_type": lbl.get("label_type", ""),
        }
        for lbl in labels
    ]
    binary_label = 1 if len(minimal_labels) > 0 else 0

    return {
        "id": str(resp_row["id"]),
        "source_id": str(resp_row["source_id"]),
        "task_type": task_type,
        "source_dataset": src_row.get("source", ""),
        "generator_model": resp_row.get("model", ""),
        "question": fields["question"],
        "reference_text": fields["reference_text"],
        "response_text": resp_row["response"],
        "binary_label": binary_label,
        "ground_truth": json.dumps(minimal_labels, ensure_ascii=False),
        # Pre-built chat prompts for both RLSeek (cot_seek) and Baseline (cot)
        "prompt": build_chat_messages(
            task_type=task_type,
            reference=fields["reference_text"],
            response=resp_row["response"],
            question=fields["question"],
            mode="cot_seek",
        ),
        "prompt_cot_baseline": build_chat_messages(
            task_type=task_type,
            reference=fields["reference_text"],
            response=resp_row["response"],
            question=fields["question"],
            mode="cot",
        ),
    }


def rebalance_pos_neg(records: List[Dict[str, Any]], seed: int = 2024) -> List[Dict[str, Any]]:
    """
    Rebalance hallucinated (pos) and non-hallucinated (neg) samples per task by downsampling
    the majority class to match the minority class (following RLSeek Appendix C).
    """
    rng = random.Random(seed)
    by_task: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for rec in records:
        t = rec["task_type"]
        by_task.setdefault(t, {0: [], 1: []})[rec["binary_label"]].append(rec)

    balanced: List[Dict[str, Any]] = []
    for t in sorted(by_task.keys()):
        neg_list = by_task[t][0]
        pos_list = by_task[t][1]
        k = min(len(neg_list), len(pos_list))
        sampled_neg = rng.sample(neg_list, k)
        sampled_pos = rng.sample(pos_list, k)
        combined = sampled_neg + sampled_pos
        rng.shuffle(combined)
        balanced.extend(combined)

    rng.shuffle(balanced)
    return balanced


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_split(name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cnt = Counter((r["task_type"], r["binary_label"]) for r in rows)
    summary = {
        "total": len(rows),
        "by_task": {
            t: {"pos": cnt[(t, 1)], "neg": cnt[(t, 0)], "total": cnt[(t, 1)] + cnt[(t, 0)]}
            for t in sorted({r["task_type"] for r in rows})
        },
    }
    print(f"[{name}] total={len(rows)} -> {summary['by_task']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RAGTruth data for RLSeek reproduction.")
    parser.add_argument(
        "--ragtruth_dir",
        type=str,
        default=str(ROOT_DIR.parent / "RAGTruth" / "dataset"),
        help="Path to RAGTruth/dataset folder containing response.jsonl and source_info.jsonl",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(ROOT_DIR / "data" / "processed"),
        help="Output folder for processed JSONL splits.",
    )
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    ragtruth_dir = Path(args.ragtruth_dir)
    out_dir = Path(args.out_dir)

    with (ragtruth_dir / "source_info.jsonl").open("r", encoding="utf-8") as f:
        sources = {row["source_id"]: row for row in (json.loads(line) for line in f if line.strip())}

    train_raw: List[Dict[str, Any]] = []
    test_all: List[Dict[str, Any]] = []

    with (ragtruth_dir / "response.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            resp = json.loads(line)
            if resp.get("quality") != "good":
                continue
            src = sources[resp["source_id"]]
            rec = build_record(resp, src)
            if resp["split"] == "train":
                train_raw.append(rec)
            elif resp["split"] == "test":
                test_all.append(rec)

    # Group-by-source_id dev split (30 source_ids per task -> ~180 dev samples per task)
    rng = random.Random(args.seed)
    val_source_ids = set()
    for task in ["QA", "Summary", "Data2txt"]:
        seen_sids: List[str] = []
        for r in train_raw:
            if r["task_type"] == task and r["source_id"] not in seen_sids:
                seen_sids.append(r["source_id"])
        val_source_ids.update(rng.sample(seen_sids, 30))

    train_split = [r for r in train_raw if r["source_id"] not in val_source_ids]
    val_split = [r for r in train_raw if r["source_id"] in val_source_ids]

    # Balanced splits
    train_all_balanced = rebalance_pos_neg(train_split, seed=args.seed)
    train_qa_balanced = rebalance_pos_neg(
        [r for r in train_split if r["task_type"] == "QA"], seed=args.seed
    )
    val_qa = [r for r in val_split if r["task_type"] == "QA"]
    test_qa = [r for r in test_all if r["task_type"] == "QA"]

    # Also create a fast 600-sample balanced QA training subset for quick 1-session Kaggle GRPO run
    qa_pos = [r for r in train_qa_balanced if r["binary_label"] == 1][:300]
    qa_neg = [r for r in train_qa_balanced if r["binary_label"] == 0][:300]
    train_qa_fast600 = qa_pos + qa_neg
    rng.shuffle(train_qa_fast600)

    write_jsonl(out_dir / "ragtruth_qa_train_balanced.jsonl", train_qa_balanced)
    write_jsonl(out_dir / "ragtruth_qa_train_fast600.jsonl", train_qa_fast600)
    write_jsonl(out_dir / "ragtruth_qa_val.jsonl", val_qa)
    write_jsonl(out_dir / "ragtruth_qa_test.jsonl", test_qa)
    write_jsonl(out_dir / "ragtruth_all_train_balanced.jsonl", train_all_balanced)
    write_jsonl(out_dir / "ragtruth_all_test.jsonl", test_all)

    stats = {
        "ragtruth_qa_train_balanced": summarize_split("ragtruth_qa_train_balanced", train_qa_balanced),
        "ragtruth_qa_train_fast600": summarize_split("ragtruth_qa_train_fast600", train_qa_fast600),
        "ragtruth_qa_val": summarize_split("ragtruth_qa_val", val_qa),
        "ragtruth_qa_test": summarize_split("ragtruth_qa_test", test_qa),
        "ragtruth_all_train_balanced": summarize_split("ragtruth_all_train_balanced", train_all_balanced),
        "ragtruth_all_test": summarize_split("ragtruth_all_test", test_all),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved processed splits to: {out_dir}")


if __name__ == "__main__":
    main()
