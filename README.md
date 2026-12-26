# GR2-QA3-RAG: Nghiên cứu Kiểm chứng Bằng chứng trong Retrieval-Augmented Generation

Kho mã nguồn phục vụ học phần **Graduation Research 2 (Đề tài QA3)**, gồm hai phần nối tiếp:

1. **Tái hiện RLSeek (ACL 2026)** (*Evidence-Grounded Reasoning for RAG Hallucination Detection*): Huấn luyện bộ phát hiện hallucination mức span dựa trên `Qwen/Qwen2.5-7B-Instruct` với **QLoRA + GRPO** và hàm phạt trích dẫn nguyên văn bằng **Suffix Automaton (LCS)**.
2. **Hệ thống QA3 (Evidence-Verified Iterative RAG)**: Tích hợp bộ **RLSeek-7B Verifier** làm bước hậu kiểm độc lập sau khi sinh câu trả lời trên bài toán hỏi đáp nhiều bước (*HotpotQA, 2WikiMultiHopQA, MuSiQue*).

---

## Các cấu hình thực nghiệm chính

- **`Standard RAG`**: Truy xuất 1 lượt $\rightarrow$ Sinh câu trả lời (kèm cấu hình đối chứng ngân sách tài liệu `top_k=6`).
- **`RAG + Verifier`**: Truy xuất $\rightarrow$ Sinh câu trả lời $\rightarrow$ RLSeek Verifier hậu kiểm kèm trích dẫn `<quote>` $\rightarrow$ Sửa hoặc lược bỏ phần thiếu căn cứ.
- **`Iterative RAG + Verifier`**: Kết hợp RLSeek với kiểm tra **tính đầy đủ của bằng chứng (`Sufficiency-Aware`)** — khi thiếu dữ kiện hoặc câu trả lời nháp chưa đủ thông tin, hệ thống tạo `sub-query` để truy xuất bổ sung trước khi trả lời và kiểm chứng lại.

---

## Tiêu chí đánh giá

- **RLSeek (trên `RAGTruth-QA`)**: Span-level P/R/F1, Sample-level P/R/F1, FNR/FPR, Valid Quote (%) và LCS Overlap (%).
- **QA3 RAG (trên Multi-hop QA)**: Answer EM/F1, Hallucination Rate, Faithfulness, Evidence Attribution (Valid Quote %, LCS Overlap %, Supporting Passage Recall), Số vòng truy xuất và Latency.

---

## Cấu trúc thư mục

```text
GR2-QA3-RAG/
├── src/
│   ├── rlseek/
│   │   ├── prompts.py          # Prompt CoT và CoT-Seek (có <quote>)
│   │   ├── reward.py           # Hàm thưởng Span-F1 và phạt trích dẫn LCS (Suffix Automaton)
│   │   └── evaluate.py         # Đánh giá Span-F1, Sample-F1, FNR/FPR và hành vi trích dẫn
│   └── qa3/
│       ├── retriever.py        # BM25Retriever và DenseRetriever (BAAI/bge-base-en-v1.5)
│       ├── models.py           # Engine dùng chung Qwen2.5-7B-Instruct (bật/tắt PEFT Adapter)
│       ├── verifier.py         # RLSeekVerifier (hỗ trợ nhãn Supported / Contradicted / Insufficient)
│       ├── pipeline.py         # Pipeline Standard RAG, RAG + Verifier và Iterative RAG + Verifier
│       └── metrics.py          # Tổng hợp 6 tiêu chí đánh giá QA3
├── scripts/
│   ├── prepare_ragtruth_data.py
│   └── prepare_multihop_qa.py
├── notebooks/                  # Các notebook thực nghiệm RLSeek và QA3
├── results/                    # Kết quả baseline, adapter và log đánh giá
├── tests/
│   └── test_rlseek_and_qa3.py  # Kiểm thử đơn vị cho RLSeek và QA3
└── requirements.txt
```
