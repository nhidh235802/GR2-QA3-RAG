"""
Standalone evaluation module for RLSeek on RAGTruth (Appendix E & Appendix G metrics).

Computes:
1. Dataset-level Span-F1 (micro character-level Precision, Recall, F1 per task + Macro Average, Table 1)
2. Sample-level Binary Hallucination Detection (Precision, Recall, F1, FNR, FPR, Table 2 & Table 7)
3. Quotation Faithfulness Statistics (Valid Quote Set %, Avg LCS Overlap %, Avg # Quotes, Format Error %)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .reward import (
    calculate_quotation_penalty,
    compute_char_overlap,
    extract_hallucination_dict,
    find_start_end_index,
    parse_ground_truth_labels,
)


def evaluate_predictions(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate a list of prediction records.
    Each record must contain:
      - `task_type`: 'QA' | 'Summary' | 'Data2txt' (defaults to 'QA' if omitted)
      - `response` (or `response_text`): LLM generated text T
      - `reference` (or `reference_text`): Grounding source D
      - `labels` (or `ground_truth`): List/JSON of gold spans [{'start': int, 'end': int, ...}]
      - `model_output` (or `prediction`): Raw CoT output string from the detector model
    """
    # Per-task character-level accumulators for Dataset-level Span-F1 (RLSeek Appendix E)
    task_char_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "pred": 0, "gold": 0, "count": 0})

    # Sample-level binary classification accumulators
    binary_stats = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    task_binary_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})

    # Process-level quotation stats
    total_samples = 0
    format_errors = 0
    valid_quote_sets = 0
    overlap_sum = 0.0
    valid_overlap_sum = 0.0
    quote_num_sum = 0.0

    for rec in records:
        total_samples += 1
        task = rec.get("task_type", "QA")
        response = rec.get("response_text") if "response_text" in rec else rec["response"]
        reference = rec.get("reference_text") if "reference_text" in rec else rec.get("reference", "")
        raw_labels = rec.get("ground_truth") if "ground_truth" in rec else rec.get("labels", [])
        gold_list = parse_ground_truth_labels(raw_labels)
        model_out = rec.get("model_output", rec.get("prediction", ""))

        gold_spans: List[Tuple[int, int]] = [
            (int(x["start"]), int(x["end"])) for x in gold_list if "start" in x and "end" in x
        ]

        extracted_list = extract_hallucination_dict(model_out)
        if extracted_list is None:
            format_errors += 1
            pred_spans: List[Tuple[int, int]] = []
        else:
            pred_spans = []
            for span_str in extracted_list:
                s, e = find_start_end_index(response, span_str, strict=False)
                if (s, e) != (-1, -1):
                    pred_spans.append((s, e))

        tp_c, pred_c, gold_c = compute_char_overlap(gold_spans, pred_spans)
        task_char_stats[task]["tp"] += tp_c
        task_char_stats[task]["pred"] += pred_c
        task_char_stats[task]["gold"] += gold_c
        task_char_stats[task]["count"] += 1

        gt_has_halu = gold_c > 0
        pred_has_halu = pred_c > 0
        if gt_has_halu and pred_has_halu:
            key = "tp"
        elif (not gt_has_halu) and pred_has_halu:
            key = "fp"
        elif (not gt_has_halu) and (not pred_has_halu):
            key = "tn"
        else:
            key = "fn"
        binary_stats[key] += 1
        task_binary_stats[task][key] += 1

        q_stats = calculate_quotation_penalty(model_out, reference)
        if q_stats["is_valid_quote_set"] > 0.5:
            valid_quote_sets += 1
            valid_overlap_sum += q_stats["avg_overlap"]
        overlap_sum += q_stats["avg_overlap"]
        quote_num_sum += q_stats["quote_num"]

    def _prf(tp: float, pred: float, gold: float) -> Dict[str, float]:
        p = (tp / pred * 100.0) if pred > 0 else 0.0
        r = (tp / gold * 100.0) if gold > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"precision": round(p, 2), "recall": round(r, 2), "f1": round(f1, 2)}

    def _binary_metrics(b: Dict[str, int]) -> Dict[str, float]:
        tp, fp, tn, fn = b["tp"], b["fp"], b["tn"], b["fn"]
        prf = _prf(tp, tp + fp, tp + fn)
        fnr = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        return {**prf, "fnr": round(fnr, 2), "fpr": round(fpr, 2)}

    span_by_task: Dict[str, Dict[str, Any]] = {}
    for task, st in sorted(task_char_stats.items()):
        span_by_task[task] = {
            "num_samples": st["count"],
            "span_level": _prf(st["tp"], st["pred"], st["gold"]),
            "sample_level": _binary_metrics(task_binary_stats[task]),
        }

    # Macro-average across tasks (matches "Average" column in RLSeek Table 1)
    if span_by_task:
        macro_p = sum(v["span_level"]["precision"] for v in span_by_task.values()) / len(span_by_task)
        macro_r = sum(v["span_level"]["recall"] for v in span_by_task.values()) / len(span_by_task)
        macro_f1 = sum(v["span_level"]["f1"] for v in span_by_task.values()) / len(span_by_task)
    else:
        macro_p = macro_r = macro_f1 = 0.0

    # Micro overall span-level
    tot_tp = sum(st["tp"] for st in task_char_stats.values())
    tot_pred = sum(st["pred"] for st in task_char_stats.values())
    tot_gold = sum(st["gold"] for st in task_char_stats.values())

    return {
        "total_samples": total_samples,
        "by_task": span_by_task,
        "span_level_macro_avg": {
            "precision": round(macro_p, 2),
            "recall": round(macro_r, 2),
            "f1": round(macro_f1, 2),
        },
        "span_level_micro_overall": _prf(tot_tp, tot_pred, tot_gold),
        "sample_level_overall": _binary_metrics(binary_stats),
        "quotation_behavior": {
            "format_error_rate_pct": round(format_errors / max(1, total_samples) * 100.0, 2),
            "valid_quote_set_pct": round(valid_quote_sets / max(1, total_samples) * 100.0, 2),
            "avg_lcs_overlap_all_pct": round(overlap_sum / max(1, total_samples) * 100.0, 2),
            "avg_lcs_overlap_valid_only_pct": round(valid_overlap_sum / max(1, valid_quote_sets) * 100.0, 2),
            "avg_quotes_per_sample": round(quote_num_sum / max(1, total_samples), 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RLSeek / CoT hallucination detection predictions.")
    parser.add_argument("--pred_file", type=str, required=True, help="Path to JSONL prediction file.")
    parser.add_argument("--save_report", type=str, default="", help="Optional path to save JSON metric summary.")
    args = parser.parse_args()

    pred_path = Path(args.pred_file)
    with pred_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    report = evaluate_predictions(records)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.save_report:
        out_path = Path(args.save_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
