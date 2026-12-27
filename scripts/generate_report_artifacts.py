"""
Generate publication-quality charts from all completed GR2-QA3-RAG experiments.
Outputs PNG figures into `docs/figures/` at 200 DPI.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def moving_avg(values, window=5):
    arr = np.array(values, dtype=float)
    out = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = arr[start : i + 1].mean()
    return out


def plot_training_curves():
    rlseek_log = json.loads((ROOT / "results/rlseek/checkpoints/qwen25_7b_qlora_rlseek/training_log_history.json").read_text(encoding="utf-8"))
    grpo_log = json.loads((ROOT / "results/grpo/checkpoints/qwen25_7b_qlora_grpo_no_penalty/training_log_history.json").read_text(encoding="utf-8"))

    r_steps = [x["step"] for x in rlseek_log if "reward" in x]
    r_rew = [x["reward"] for x in rlseek_log if "reward" in x]
    r_len = [x["completions/mean_length"] for x in rlseek_log if "reward" in x]
    r_kl = [x["kl"] for x in rlseek_log if "reward" in x]

    g_steps = [x["step"] for x in grpo_log if "reward" in x]
    g_rew = [x["reward"] for x in grpo_log if "reward" in x]
    g_len = [x["completions/mean_length"] for x in grpo_log if "reward" in x]
    g_kl = [x["kl"] for x in grpo_log if "reward" in x]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Reward
    axes[0].plot(r_steps, r_rew, color="#d62728", alpha=0.22, linewidth=1.2)
    axes[0].plot(r_steps, moving_avg(r_rew, 7), color="#d62728", linewidth=2.2, label="RLSeek (w/ LCS Penalty)")
    axes[0].plot(g_steps, g_rew, color="#1f77b4", alpha=0.22, linewidth=1.2)
    axes[0].plot(g_steps, moving_avg(g_rew, 7), color="#1f77b4", linewidth=2.2, label="GRPO (w/o Penalty)")
    axes[0].axhline(0, color="#666", linewidth=0.8, linestyle=":")
    axes[0].set_title("Training Reward (MA-7)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Mean Reward")
    axes[0].legend(loc="best")

    # Mean Completion Length
    axes[1].plot(r_steps, moving_avg(r_len, 7), color="#d62728", linewidth=2.2, label="RLSeek (w/ LCS Penalty)")
    axes[1].plot(g_steps, moving_avg(g_len, 7), color="#1f77b4", linewidth=2.2, label="GRPO (w/o Penalty)")
    axes[1].set_title("Mean CoT Completion Length (Tokens)")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Tokens")
    axes[1].legend(loc="best")

    # KL Divergence
    axes[2].plot(r_steps, r_kl, color="#d62728", linewidth=2.0, label="RLSeek (w/ LCS Penalty)")
    axes[2].plot(g_steps, g_kl, color="#1f77b4", linewidth=2.0, label="GRPO (w/o Penalty)")
    axes[2].set_title("KL Divergence vs Reference")
    axes[2].set_xlabel("Training Step")
    axes[2].set_ylabel("KL")
    axes[2].legend(loc="best")

    fig.suptitle("GRPO Training Dynamics on RAGTruth-QA (Qwen2.5-7B-Instruct, 4-bit QLoRA, 100 Steps)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "01_rlseek_vs_grpo_training_curves.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_rlseek_ablation():
    base = json.loads((ROOT / "results/baseline/baseline_comparison_report.json").read_text(encoding="utf-8"))
    grpo = json.loads((ROOT / "results/grpo/eval/eval_report_grpo.json").read_text(encoding="utf-8"))
    rlseek = json.loads((ROOT / "results/rlseek/eval/eval_report_rlseek.json").read_text(encoding="utf-8"))

    labels = ["CoT\n(w/o RL&Seek)", "CoT-Seek\n(w/o RL)", "GRPO\n(w/o Penalty)", "RLSeek-7B\n(w/ LCS Penalty)"]
    reps = [
        base["Qwen2.5-7B-CoT (w/o RL&Seek)"],
        base["Qwen2.5-7B-CoT-Seek (w/o RL)"],
        grpo,
        rlseek,
    ]
    span_f1 = [r["span_level_micro_overall"]["f1"] for r in reps]
    sample_f1 = [r["sample_level_overall"]["f1"] for r in reps]
    valid_q = [r["quotation_behavior"]["valid_quote_set_pct"] for r in reps]
    lcs_all = [r["quotation_behavior"]["avg_lcs_overlap_all_pct"] for r in reps]

    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - 1.5 * w, span_f1, w, label="Span-F1 (%)", color="#1f77b4")
    b2 = ax.bar(x - 0.5 * w, sample_f1, w, label="Sample-F1 (%)", color="#ff7f0e")
    b3 = ax.bar(x + 0.5 * w, valid_q, w, label="Valid Quote Set (%)", color="#2ca02c")
    b4 = ax.bar(x + 1.5 * w, lcs_all, w, label="Avg LCS Overlap (%)", color="#d62728")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.8, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Part 1 Ablation on RAGTruth-QA Test (N = 875): Detection & Evidence Grounding")
    ax.legend(ncol=4, loc="upper left")
    plt.tight_layout()
    out = FIG_DIR / "02_rlseek_ablation_ragtruth_qa.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def load_qa3_table():
    datasets = [
        ("HotpotQA", "dm25_hotpotqa/qa3_summary_hotpotqa.json", "hotpotqa/qa3_v2_summary_hotpotqa_bm25_rlseek.json"),
        ("2WikiMultiHopQA", "dm25_multihopqa/qa3_summary_2wikimultihopqa.json", "2wikimultihopqa/qa3_v2_summary_2wikimultihopqa_bm25_rlseek.json"),
        ("MuSiQue", "dm25_musique/qa3_summary_musique.json", "musique/qa3_v2_summary_musique_bm25_rlseek.json"),
    ]
    data = {}
    for ds_label, p_v1, p_v2 in datasets:
        v1 = json.loads((ROOT / "results/rlseek_test_dataset" / p_v1).read_text(encoding="utf-8"))
        v2 = json.loads((ROOT / "results/rlseek_suficiency-aware" / p_v2).read_text(encoding="utf-8"))
        data[ds_label] = {
            "Std RAG (k=3)": v1["standard_rag"],
            "Std RAG (k=6)": v2["standard_rag_topk6"],
            "RAG + Verifier": v1["rag_verifier"],
            "Iter + Vanilla RLSeek": v1["iterative_rag_verifier"],
            "Iter + Suff. RLSeek": v2["iterative_sufficiency_rlseek"],
        }
    return data


def plot_qa3_comparison(data):
    ds_names = list(data.keys())
    cfgs = ["Std RAG (k=3)", "Std RAG (k=6)", "RAG + Verifier", "Iter + Vanilla RLSeek", "Iter + Suff. RLSeek"]
    colors = ["#9aa0a6", "#6c757d", "#4e79a7", "#f28e2b", "#d62728"]

    metrics = [
        ("answer_f1_pct", "Answer F1 (%) — Higher is Better", 66),
        ("hallucination_rate_pct", "Hallucination Rate (%) — Lower is Better", 29),
        ("supporting_passage_recall_pct", "Supporting Passage Recall (%) — Higher is Better", 102),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    x = np.arange(len(ds_names))
    w = 0.16

    for ax, (key, title, ymax) in zip(axes, metrics):
        for i, cfg in enumerate(cfgs):
            vals = [data[ds][cfg][key] for ds in ds_names]
            bars = ax.bar(x + (i - 2) * w, vals, w, label=cfg, color=colors[i])
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=7.0, xytext=(0, 2), textcoords="offset points", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_names)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("%")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=True)
    fig.suptitle("Part 2 QA3 Multi-Hop Evaluation (BM25, N = 100 Questions / Dataset)", fontsize=13.5, fontweight="bold", y=1.10)
    plt.tight_layout()
    out = FIG_DIR / "03_qa3_multihop_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_tradeoff_and_budget(data):
    cfgs = ["Std RAG (k=3)", "Std RAG (k=6)", "RAG + Verifier", "Iter + Vanilla RLSeek", "Iter + Suff. RLSeek"]
    colors = ["#9aa0a6", "#6c757d", "#4e79a7", "#f28e2b", "#d62728"]
    markers = ["o", "s", "^", "D", "*"]
    sizes = [120, 120, 140, 140, 260]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Left: Macro-avg Answer F1 vs Avg Passages Used (Fair Retrieval Budget!)
    for i, cfg in enumerate(cfgs):
        avg_f1 = np.mean([data[ds][cfg]["answer_f1_pct"] for ds in data])
        avg_pass = np.mean([data[ds][cfg]["avg_passages_used"] for ds in data])
        avg_halu = np.mean([data[ds][cfg]["hallucination_rate_pct"] for ds in data])
        axes[0].scatter(avg_pass, avg_f1, s=sizes[i], c=colors[i], marker=markers[i], label=cfg, edgecolors="black", linewidth=0.6, zorder=4)
        axes[0].annotate(f"{cfg}\n(Halu={avg_halu:.1f}%)", (avg_pass, avg_f1),
                         fontsize=7.8, xytext=(6, -4 if i != 1 else -22), textcoords="offset points")
    axes[0].set_title("Macro-Avg Answer F1 vs Passages Read (Fair Budget)")
    axes[0].set_xlabel("Avg Unique Passages Used")
    axes[0].set_ylabel("Macro-Avg Answer F1 (%)")
    axes[0].set_xlim(2.6, 6.9)
    axes[0].set_ylim(18, 46)

    # Right: Macro-avg Hallucination Rate vs Avg Latency
    for i, cfg in enumerate(cfgs):
        avg_halu = np.mean([data[ds][cfg]["hallucination_rate_pct"] for ds in data])
        avg_lat = np.mean([data[ds][cfg]["avg_latency_sec"] for ds in data])
        avg_f1 = np.mean([data[ds][cfg]["answer_f1_pct"] for ds in data])
        axes[1].scatter(avg_lat, avg_halu, s=sizes[i], c=colors[i], marker=markers[i], label=cfg, edgecolors="black", linewidth=0.6, zorder=4)
        dx = 6 if avg_lat < 65 else -78
        dy = 6 if i not in (3, 1) else -18
        axes[1].annotate(f"{cfg}\n(F1={avg_f1:.1f}%)", (avg_lat, avg_halu),
                         fontsize=7.8, xytext=(dx, dy), textcoords="offset points")
    axes[1].set_title("Macro-Avg Hallucination Rate vs End-to-End Latency")
    axes[1].set_xlabel("Avg Latency per Question (seconds)")
    axes[1].set_ylabel("Macro-Avg Hallucination Rate (%)")
    axes[1].set_xlim(-2, 92)
    axes[1].set_ylim(-1.5, 19.5)

    fig.suptitle("Quality–Efficiency Trade-off Across All 3 Multi-Hop Datasets (300 Questions Total)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "04_qa3_tradeoff_budget_and_latency.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_base_vs_rlseek_verifier():
    base_v = json.loads((ROOT / "results/rlseek_suficiency-aware/hotpotqa_base/qa3_v2_summary_hotpotqa_bm25_base.json").read_text(encoding="utf-8"))["iterative_sufficiency_base"]
    rl_v = json.loads((ROOT / "results/rlseek_suficiency-aware/hotpotqa/qa3_v2_summary_hotpotqa_bm25_rlseek.json").read_text(encoding="utf-8"))["iterative_sufficiency_rlseek"]

    labels = ["Answer EM\n(%)", "Answer F1\n(%)", "Halu Rate ↓\n(%)", "Valid Quote\n(%)", "LCS Overlap\n(%)", "Passage Recall\n(%)"]
    keys = ["answer_em_pct", "answer_f1_pct", "hallucination_rate_pct", "evidence_valid_quote_pct", "evidence_quote_lcs_overlap_pct", "supporting_passage_recall_pct"]
    vals_base = [base_v[k] for k in keys]
    vals_rl = [rl_v[k] for k in keys]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    b1 = ax.bar(x - w / 2, vals_base, w, label="Base Qwen2.5-7B CoT-Seek (w/o RL)", color="#4e79a7")
    b2 = ax.bar(x + w / 2, vals_rl, w, label="RLSeek-7B QLoRA (100 steps)", color="#d62728")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8.2, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 99)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Verifier Ablation on HotpotQA (Sufficiency-Aware Iterative RAG): Base vs RLSeek-7B")
    ax.legend(loc="upper right")
    plt.tight_layout()
    out = FIG_DIR / "05_hotpotqa_base_vs_rlseek_verifier.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def main():
    plot_training_curves()
    plot_rlseek_ablation()
    data = load_qa3_table()
    plot_qa3_comparison(data)
    plot_tradeoff_and_budget(data)
    plot_base_vs_rlseek_verifier()
    print("All 5 figures generated successfully in", FIG_DIR)


if __name__ == "__main__":
    main()
