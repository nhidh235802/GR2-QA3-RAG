# GR2-QA3-RAG: Nghiên cứu Kiểm chứng Bằng chứng trong Retrieval-Augmented Generation

Repo phục vụ học phần **Graduation Research 2 (Đề tài QA3)**, bao gồm hai phần nối tiếp nhau:
1. **Phần 1 – Tái hiện bài báo RLSeek (ACL 2026)** (*Evidence-Grounded Reasoning for RAG Hallucination Detection*) bằng mô hình **`Qwen/Qwen2.5-7B-Instruct` + `4-bit QLoRA` + `GRPO`** trên phần cứng **Kaggle Free (`2x GPU T4`)**.
2. **Phần 2 – Triển khai Hệ thống QA3**: Tích hợp bộ **RLSeek-7B Verifier** vào pipeline hỏi đáp nhiều bước (Multi-hop QA) để so sánh công bằng **3 cấu hình** (`Standard RAG`, `RAG + Verifier`, `Iterative RAG + Verifier`) trên **6 tiêu chí đánh giá**.

---

## Cấu trúc thư mục

```text
GR2-QA3-RAG/
├── src/
│   ├── rlseek/
│   │   ├── prompts.py          # Prompt chuẩn bài báo RLSeek (Appendix B: CoT thường vs CoT-Seek có <quote>)
│   │   ├── reward.py           # Hàm thưởng Span-F1 + Suffix Automaton LCS Quotation Penalty + TRL wrapper
│   │   └── evaluate.py         # Đo Dataset-level Span-F1, Sample-level F1/FNR/FPR, Valid Quote % & LCS Overlap %
│   └── qa3/
│       ├── retriever.py        # BM25Retriever & DenseRetriever (BAAI/bge-base-en-v1.5)
│       ├── models.py           # Engine dùng chung Qwen2.5-7B-Instruct (bật/tắt PEFT Adapter cho Verifier/Generator)
│       ├── verifier.py         # RLSeekVerifier + phân loại Supported / Contradicted / Insufficient
│       ├── pipeline.py         # 3 cấu hình: Standard RAG, RAG + Verifier, Iterative RAG + Verifier
│       └── metrics.py          # 6 tiêu chí đánh giá QA3 (EM/F1, Hallucination Rate, Faithfulness, Attribution, Rounds, Latency)
├── scripts/
│   ├── prepare_ragtruth_data.py # Chuyển đổi RAGTruth gốc sang các tập JSONL chuẩn RLSeek
│   ├── prepare_multihop_qa.py   # Tải & chuẩn hóa HotpotQA / 2WikiMultiHopQA / MuSiQue
│   └── package_for_kaggle.py    # Nén src + scripts + data/processed thành kaggle_upload_bundle.zip
├── notebooks/
│   ├── 01_rlseek_baseline_eval_kaggle.ipynb     # Bước 1 trên Kaggle: So sánh Qwen2.5-7B CoT vs CoT-Seek (chưa RL)
│   ├── 02_rlseek_grpo_qlora_7b_kaggle.ipynb     # Bước 2 trên Kaggle: Fine-tune Qwen2.5-7B QLoRA với GRPO + RLSeek Reward
│   └── 03_qa3_rag_experiments_kaggle.ipynb      # Bước 3 trên Kaggle: Chạy 3 cấu hình QA3 RAG trên Multi-hop QA
├── tests/
│   └── test_rlseek_and_qa3.py   # Bộ kiểm thử tự động toàn bộ thuật toán & pipeline
└── requirements.txt
```

---

## Hướng dẫn chạy trên máy Local & Kaggle Free (2x GPU T4)

### 1. Tại máy Local (Chuẩn bị dữ liệu & Đóng gói)
```powershell
python scripts/prepare_ragtruth_data.py
python scripts/package_for_kaggle.py
python -m unittest discover -s tests -v
```
Sau khi chạy xong, bạn sẽ có file `kaggle_upload_bundle.zip` ngay tại thư mục gốc để upload 1 lần duy nhất lên **Kaggle Datasets** (ví dụ đặt tên dataset là `gr2-qa3-rag-bundle`).

### 2. Trên Kaggle (Bật `Accelerator: GPU T4 x2` và `Internet: On`)
1. **Chạy `notebooks/01_rlseek_baseline_eval_kaggle.ipynb`**: Thu bảng kết quả đối chứng khi chưa có RL (`CoT` vs `CoT-Seek`).
2. **Chạy `notebooks/02_rlseek_grpo_qlora_7b_kaggle.ipynb`**:
   - Lần 1: để `EXPERIMENT_MODE = "rlseek"` (có phạt trích dẫn LCS) $\rightarrow$ thu được adapter `rlseek_7b_qlora_rlseek.zip` và bảng điểm test.
   - Lần 2 (Ablation đối chứng): đổi `EXPERIMENT_MODE = "grpo_no_penalty"` $\rightarrow$ chứng minh vai trò của hàm phạt trích dẫn giống Bảng 4 bài báo.
3. **Chạy `notebooks/03_qa3_rag_experiments_kaggle.ipynb`**: Gắn thêm file adapter `rlseek_7b_qlora_rlseek.zip` vào Input của Kaggle để chạy so sánh 3 cấu hình QA3 RAG trên `HotpotQA` / `2WikiMultiHopQA`.
