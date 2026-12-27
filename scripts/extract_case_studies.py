"""
Extract representative, verified Case Studies from completed QA3 trace files
and save them into `docs/case_studies.md`.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qa3.metrics import compute_em_and_f1


def load_map(rel_path: str):
    p = ROOT / rel_path
    with p.open("r", encoding="utf-8") as f:
        return {json.loads(l)["id"]: json.loads(l) for l in f if l.strip()}


def clean_inline(text: str, limit: int = 380) -> str:
    s = " ".join((text or "").split())
    return s[:limit] + ("..." if len(s) > limit else "")


def main():
    lines = [
        "# Case Studies thực tế trích xuất từ log thực nghiệm QA3",
        "",
        "Các ví dụ dưới đây được trích nguyên văn từ file `*_traces.jsonl` trong `results/` để dùng trực tiếp trong phần phân tích định tính & Case Study của báo cáo.",
        "",
    ]

    # --- CASE 1: 2WikiMultiHopQA — Sufficiency-Aware saves a question where k=3, k=6, and Vanilla RLSeek ALL failed! ---
    w_std3 = load_map("results/rlseek_test_dataset/dm25_multihopqa/qa3_results_2wikimultihopqa/standard_rag_2wikimultihopqa_traces.jsonl")
    w_std6 = load_map("results/rlseek_suficiency-aware/2wikimultihopqa/qa3_v2_2wikimultihopqa_bm25_rlseek/standard_rag_topk6_2wikimultihopqa_traces.jsonl")
    w_van = load_map("results/rlseek_test_dataset/dm25_multihopqa/qa3_results_2wikimultihopqa/iterative_rag_verifier_2wikimultihopqa_traces.jsonl")
    w_suf = load_map("results/rlseek_suficiency-aware/2wikimultihopqa/qa3_v2_2wikimultihopqa_bm25_rlseek/iterative_sufficiency_rlseek_2wikimultihopqa_traces.jsonl")

    c1_ids = [
        qid for qid, s in w_suf.items()
        if compute_em_and_f1(s["final_answer"], s["gold_answer"])["em"] == 1.0
        and compute_em_and_f1(w_std3[qid]["final_answer"], s["gold_answer"])["f1"] == 0.0
        and compute_em_and_f1(w_std6[qid]["final_answer"], s["gold_answer"])["f1"] == 0.0
        and compute_em_and_f1(w_van[qid]["final_answer"], s["gold_answer"])["f1"] == 0.0
        and s["retrieval_rounds"] >= 2
        and len(s["final_hallucinated_spans"]) == 0
    ]
    lines.append(f"## Case 1 — `2WikiMultiHopQA`: `Sufficiency-Aware RLSeek` cứu thành công câu hỏi mà cả `k=3`, `k=6` lẫn `Vanilla RLSeek` đều thất bại ({len(c1_ids)} câu tương tự trong tập 100 câu)")
    lines.append("")
    if c1_ids:
        qid = c1_ids[0]
        s, s3, s6, sv = w_suf[qid], w_std3[qid], w_std6[qid], w_van[qid]
        lines += [
            f"- **ID câu hỏi:** `{qid}`",
            f"- **Câu hỏi:** *{s['question']}*",
            f"- **Đáp án chuẩn (Gold):** `{s['gold_answer']}`",
            f"- **Tài liệu vàng (Supporting Titles):** `{s['gold_supporting_titles']}`",
            "",
            "| Cấu hình | Số vòng | Số đoạn | Trả lời cuối | EM | Hallucination |",
            "| :--- | :---: | :---: | :--- | :---: | :---: |",
            f"| `Standard RAG (k=3)` | {s3['retrieval_rounds']} | {s3['num_passages_used']} | {clean_inline(s3['final_answer'], 220)} | 0 | {len(s3['final_hallucinated_spans'])} span |",
            f"| `Standard RAG (k=6)` | {s6['retrieval_rounds']} | {s6['num_passages_used']} | {clean_inline(s6['final_answer'], 220)} | 0 | {len(s6['final_hallucinated_spans'])} span |",
            f"| `Iterative + Vanilla RLSeek` | {sv['retrieval_rounds']} | {sv['num_passages_used']} | {clean_inline(sv['final_answer'], 220)} | 0 | {len(sv['final_hallucinated_spans'])} span |",
            f"| **`Iterative + Sufficiency RLSeek`** | **{s['retrieval_rounds']}** | **{s['num_passages_used']}** | **{clean_inline(s['final_answer'], 260)}** | **1** | **0 span** |",
            "",
            "**Diễn biến truy xuất lặp của `Sufficiency-Aware RLSeek`:**",
        ]
        for step in s["trace"]:
            if "draft_answer" in step:
                lines.append(
                    f"- **Vòng {step['round']}** | Query: `{step.get('query')}` | Passages: `{step.get('num_passages')}` | "
                    f"Verifier status: `{step.get('verifier_status')}` (is_abstention=`{step.get('is_abstention')}`)"
                )
        lines.append(f"- **Danh sách tiêu đề đã truy xuất:** `{s['retrieved_titles']}`")
        lines.append("")

    # --- CASE 2: HotpotQA — Standard RAG hallucinated, RLSeek Verifier caught & fixed/abstained with <quote> ---
    h_std3 = load_map("results/rlseek_test_dataset/dm25_hotpotqa/qa3_results_hotpotqa/standard_rag_hotpotqa_traces.jsonl")
    h_ver = load_map("results/rlseek_test_dataset/dm25_hotpotqa/qa3_results_hotpotqa/rag_verifier_hotpotqa_traces.jsonl")
    h_suf = load_map("results/rlseek_suficiency-aware/hotpotqa/qa3_v2_hotpotqa_bm25_rlseek/iterative_sufficiency_rlseek_hotpotqa_traces.jsonl")
    h_base = load_map("results/rlseek_suficiency-aware/hotpotqa_base/qa3_v2_hotpotqa_bm25_base/iterative_sufficiency_base_hotpotqa_traces.jsonl")

    c2_ids = [
        qid for qid, s3 in h_std3.items()
        if len(s3["final_hallucinated_spans"]) > 0
        and len(h_suf[qid]["final_hallucinated_spans"]) == 0
        and compute_em_and_f1(h_suf[qid]["final_answer"], h_suf[qid]["gold_answer"])["em"] == 1.0
    ]
    if not c2_ids:
        c2_ids = [
            qid for qid, s3 in h_std3.items()
            if len(s3["final_hallucinated_spans"]) > 0
            and len(h_ver[qid]["final_hallucinated_spans"]) == 0
        ]
    lines.append("## Case 2 — `HotpotQA`: `Standard RAG` bị Hallucination, `RLSeek Verifier` phát hiện và khử sạch lỗi")
    lines.append("")
    if c2_ids:
        qid = c2_ids[0]
        s3, sv, ss = h_std3[qid], h_ver[qid], h_suf[qid]
        lines += [
            f"- **ID câu hỏi:** `{qid}`",
            f"- **Câu hỏi:** *{s3['question']}*",
            f"- **Đáp án chuẩn (Gold):** `{s3['gold_answer']}`",
            f"- **`Standard RAG (k=3)`:** {clean_inline(s3['final_answer'], 280)}",
            f"  - Span bịa đặt phát hiện bởi RLSeek: `{s3['final_hallucinated_spans']}`",
            f"- **`RAG + Verifier (k=3)`:** {clean_inline(sv['final_answer'], 280)} (Halu spans: `{sv['final_hallucinated_spans']}`)",
            f"- **`Iterative + Sufficiency RLSeek`:** {clean_inline(ss['final_answer'], 280)} | Rounds=`{ss['retrieval_rounds']}` | EM=`{int(compute_em_and_f1(ss['final_answer'], ss['gold_answer'])['em'])}` | Halu=`{len(ss['final_hallucinated_spans'])}`",
            "",
        ]
        if sv["trace"] and sv["trace"][0].get("quotes"):
            lines.append(f"- **Trích dẫn `<quote>` tiêu biểu từ RLSeek Verifier:** `{clean_inline(sv['trace'][0]['quotes'][0], 280)}`")
            lines.append("")

    # --- CASE 3: MuSiQue — Multi-hop hard case rescued by Sufficiency-Aware ---
    m_std3 = load_map("results/rlseek_test_dataset/dm25_musique/qa3_results_musique/standard_rag_musique_traces.jsonl")
    m_van = load_map("results/rlseek_test_dataset/dm25_musique/qa3_results_musique/iterative_rag_verifier_musique_traces.jsonl")
    m_suf = load_map("results/rlseek_suficiency-aware/musique/qa3_v2_musique_bm25_rlseek/iterative_sufficiency_rlseek_musique_traces.jsonl")
    c3_ids = [
        qid for qid, s in m_suf.items()
        if compute_em_and_f1(s["final_answer"], s["gold_answer"])["f1"] >= 0.8
        and compute_em_and_f1(m_std3[qid]["final_answer"], s["gold_answer"])["f1"] == 0.0
        and compute_em_and_f1(m_van[qid]["final_answer"], s["gold_answer"])["f1"] == 0.0
        and s["retrieval_rounds"] >= 2
    ]
    lines.append("## Case 3 — `MuSiQue`: Câu hỏi nhiều bước khó được giải cứu qua truy xuất lặp")
    lines.append("")
    if c3_ids:
        qid = c3_ids[0]
        s, s3, sv = m_suf[qid], m_std3[qid], m_van[qid]
        lines += [
            f"- **ID câu hỏi:** `{qid}`",
            f"- **Câu hỏi:** *{s['question']}*",
            f"- **Đáp án chuẩn (Gold):** `{s['gold_answer']}`",
            f"- **`Standard RAG (k=3)`:** {clean_inline(s3['final_answer'], 240)}",
            f"- **`Iterative + Vanilla RLSeek`:** rounds=`{sv['retrieval_rounds']}` | {clean_inline(sv['final_answer'], 240)}",
            f"- **`Iterative + Sufficiency RLSeek`:** rounds=`{s['retrieval_rounds']}` | passages=`{s['num_passages_used']}` | {clean_inline(s['final_answer'], 260)}",
            "",
        ]
        for step in s["trace"]:
            if "draft_answer" in step:
                lines.append(
                    f"- **Vòng {step['round']}** | Query: `{step.get('query')}` | Status: `{step.get('verifier_status')}`"
                )
        lines.append("")

    # --- CASE 4: Honest Trade-off / Failure Case — Base Verifier right while RLSeek-7B was conservative ---
    c4_ids = [
        qid for qid, sb in h_base.items()
        if compute_em_and_f1(sb["final_answer"], sb["gold_answer"])["em"] == 1.0
        and compute_em_and_f1(h_suf[qid]["final_answer"], h_suf[qid]["gold_answer"])["em"] == 0.0
        and "insufficient information" in h_suf[qid]["final_answer"].lower()
    ]
    lines.append(f"## Case 4 — Phân tích lỗi / Trade-off trung thực: `RLSeek-7B` bảo thủ hơn `Base Verifier` ({len(c4_ids)} câu tương tự trên HotpotQA)")
    lines.append("")
    if c4_ids:
        qid = c4_ids[0]
        sb, sr = h_base[qid], h_suf[qid]
        lines += [
            f"- **ID câu hỏi:** `{qid}`",
            f"- **Câu hỏi:** *{sr['question']}*",
            f"- **Đáp án chuẩn (Gold):** `{sr['gold_answer']}`",
            f"- **`Base Qwen2.5-7B Verifier`:** rounds=`{sb['retrieval_rounds']}` | {clean_inline(sb['final_answer'], 260)} (**EM=1**)",
            f"- **`RLSeek-7B Verifier`:** rounds=`{sr['retrieval_rounds']}` | {clean_inline(sr['final_answer'], 260)} (**EM=0**, từ chối bảo thủ để tránh suy diễn thiếu căn cứ)",
            "",
            "> **Nhận xét:** Ví dụ này minh họa trực tiếp trade-off giữa **độ chặt chẽ của bằng chứng** (`RLSeek-7B`: Hallucination `2.0%`, Valid Quote `67.0%`, LCS `61.95%`) và **tỷ lệ trả lời đúng** (`Base Verifier`: Hallucination `5.0%`, Valid Quote `53.0%`, LCS `48.97%`, Answer F1 `60.15%`).",
            "",
        ]

    # --- CASE 5: Summary counts of how Sufficiency-Aware improved retrieval rounds ---
    lines.append("## Thống kê bổ trợ: Hành vi vòng lặp trước & sau khi thêm `Sufficiency-Aware`")
    lines.append("")
    lines.append("| Dataset | Vanilla RLSeek dừng sớm ở Vòng 1 (Abstain & `supported`) | Avg Rounds (Vanilla) | Avg Rounds (Sufficiency-Aware) | Δ EM (%) | Δ F1 (%) | Δ Passage Recall (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, p_van, p_suf in [
        ("HotpotQA", h_std3, h_suf),
    ]:
        pass
    datasets_meta = [
        ("HotpotQA", "results/rlseek_test_dataset/dm25_hotpotqa/qa3_results_hotpotqa/iterative_rag_verifier_hotpotqa_traces.jsonl",
         "results/rlseek_suficiency-aware/hotpotqa/qa3_v2_hotpotqa_bm25_rlseek/iterative_sufficiency_rlseek_hotpotqa_traces.jsonl",
         "results/rlseek_test_dataset/dm25_hotpotqa/qa3_summary_hotpotqa.json",
         "results/rlseek_suficiency-aware/hotpotqa/qa3_v2_summary_hotpotqa_bm25_rlseek.json"),
        ("2WikiMultiHopQA", "results/rlseek_test_dataset/dm25_multihopqa/qa3_results_2wikimultihopqa/iterative_rag_verifier_2wikimultihopqa_traces.jsonl",
         "results/rlseek_suficiency-aware/2wikimultihopqa/qa3_v2_2wikimultihopqa_bm25_rlseek/iterative_sufficiency_rlseek_2wikimultihopqa_traces.jsonl",
         "results/rlseek_test_dataset/dm25_multihopqa/qa3_summary_2wikimultihopqa.json",
         "results/rlseek_suficiency-aware/2wikimultihopqa/qa3_v2_summary_2wikimultihopqa_bm25_rlseek.json"),
        ("MuSiQue", "results/rlseek_test_dataset/dm25_musique/qa3_results_musique/iterative_rag_verifier_musique_traces.jsonl",
         "results/rlseek_suficiency-aware/musique/qa3_v2_musique_bm25_rlseek/iterative_sufficiency_rlseek_musique_traces.jsonl",
         "results/rlseek_test_dataset/dm25_musique/qa3_summary_musique.json",
         "results/rlseek_suficiency-aware/musique/qa3_v2_summary_musique_bm25_rlseek.json"),
    ]
    for name, p_van_t, p_suf_t, p_van_s, p_suf_s in datasets_meta:
        van_rows = list(load_map(p_van_t).values())
        early_stop = sum(
            1 for r in van_rows
            if "insufficient information" in r["trace"][0]["draft_answer"].lower()
            and r["trace"][0]["verifier_status"] == "supported"
        )
        sv = json.loads((ROOT / p_van_s).read_text(encoding="utf-8"))["iterative_rag_verifier"]
        ss = json.loads((ROOT / p_suf_s).read_text(encoding="utf-8"))["iterative_sufficiency_rlseek"]
        lines.append(
            f"| {name} | {early_stop}/100 | {sv['avg_retrieval_rounds']:.2f} | {ss['avg_retrieval_rounds']:.2f} | "
            f"+{ss['answer_em_pct']-sv['answer_em_pct']:.1f} | +{ss['answer_f1_pct']-sv['answer_f1_pct']:.2f} | "
            f"+{ss['supporting_passage_recall_pct']-sv['supporting_passage_recall_pct']:.2f} |"
        )

    out_path = ROOT / "docs" / "case_studies.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved", out_path)


if __name__ == "__main__":
    main()
