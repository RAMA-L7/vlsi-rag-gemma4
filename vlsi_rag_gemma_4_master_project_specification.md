# Project Specification: `vlsi-rag-gemma4`

**Project Name:** VLSI RAG Chatbot with Gemma 4 E4B (Base $\rightarrow$ RAFT Fine-Tuned)  
**Cost Target:** 100% Free & Open-Source (Local CPU app + Free Kaggle/Colab T4 GPU for training)  
**Primary Goal:** Build a reliable, verifiable VLSI Retrieval-Augmented Generation (RAG) chatbot from scratch using **Base `gemma-4-E4B-it`** first to establish a clean baseline, then fine-tune it via **4-bit QLoRA RAFT** on Kaggle T4 and swap it in via a single `.env` change to prove measurable improvements in citation accuracy and hallucination resistance.

---

## 1. Multi-Agent Ownership & Handoff Protocol

This repository is developed sequentially by two coding agents. **Never run both agents on the repository at the same time.** Always hand off on a clean Git commit where `pytest -q` passes 100%.

| Agent / Platform | Owned Directories | Responsibilities |
| :--- | :--- | :--- |
| **DeepSeek Harness (`dsh`)** | `src/`, `tests/`, `configs/`, `data/sample_docs/`, `README.md`, `requirements.txt` | Repo scaffolding, PDF ingestion, hybrid Qdrant + BM25 + FlashRank retrieval, OpenAI-compatible LLM client, FastAPI/Streamlit UI, and unit tests |
| **Antigravity** | `training/`, `eval/` | Frozen golden evaluation harness, RAFT dataset builder & validator, Unsloth Kaggle T4 QLoRA script, smoke tests, GGUF export, and Base-vs-RAFT scorecard |
| **Kaggle / Colab (Free T4)** | Remote Execution Only | Actual 4-bit QLoRA fine-tuning, 16-bit adapter merge, `Q4_K_M` GGUF quantization, and optional remote `llama-server` hosting |

### Shared Rules for All Agents
1. **Low-RAM Local Discipline ($< 8\text{ GB}$ RAM safe):** Never install PyTorch, `unsloth`, or load LLM weights inside `src/`. Keep local Python strictly CPU-lightweight (`FastEmbed`, `FlashRank`, local-disk `Qdrant`).
2. **Strict Artifact Hygiene:** `.gitignore` MUST exclude `.env`, `.venv/`, `__pycache__/`, `storage/`, `outputs/`, `.kaggle/`, `*.gguf`, `*.safetensors`, `*.bin`, and `data/raw_docs/*` (keep `.gitkeep`).
3. **Zero Paid APIs & Zero Docker:** All local storage runs on disk (`QdrantClient(path="storage/qdrant_db")`), and tests run in memory (`QdrantClient(":memory:")`).
4. **No Silent Contract Changes:** Both `src/` and `training/` MUST read the exact same system prompt, chunk wrapper, and abstention string from `configs/prompt_contract.yaml`.

---

## 2. Locked Tech Stack

| Layer | Technology | Configuration / Notes |
| :--- | :--- | :--- |
| **PDF & Doc Parser** | `pymupdf4llm` | Converts VLSI PDFs, textbooks, and manuals to clean Markdown with page numbers on CPU |
| **Chunker** | `langchain-text-splitters` | `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` (400–600 tokens, 60–80 token overlap) |
| **Dense Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`) | Lightweight CPU ONNX embeddings; fast indexing with minimal RAM |
| **Sparse Search** | `rank-bm25` | Captures exact VLSI terms (`set_false_path`, `WNS`, `CDC`, `M1.S.1`), fused with dense search via RRF |
| **Vector Database** | `qdrant-client` (Local Disk) | Persists to `./storage/qdrant_db`; no Docker or background daemon needed |
| **Reranker** | `flashrank` (`ms-marco-MiniLM-L-12-v2`) | ~34 MB CPU ONNX reranker; narrows top-15 hybrid hits to top-4 sharpest chunks (`[C1]`–`[C4]`) |
| **LLM Inference** | `llama.cpp` (`llama-server`) | OpenAI-compatible HTTP endpoint (`/v1`) serving `Q4_K_M` GGUF locally or via remote T4 tunnel |
| **Base Model (Phase 1)** | `unsloth/gemma-4-E4B-it-GGUF` (`Q4_K_M`) | Unmodified baseline model; non-thinking mode enabled for low-latency RAG |
| **Fine-Tuned Model (Phase 3)** | Custom RAFT `gemma-4-E4B-it` (`Q4_K_M`) | Drop-in `.env` swap after Kaggle QLoRA training |
| **Backend & UI** | `FastAPI` + `Streamlit` | `/health`, `/ingest`, `/query` endpoints + minimal chat UI with expandable `[C1]`–`[C4]` source cards |
| **Fine-Tuning Stack** | `Unsloth` + `TRL` + `PEFT` | Runs remotely on Kaggle T4 GPU only (`train_gemma4_e4b_kaggle.py`) |

---

## 3. Target Repository Structure

```text
vlsi-rag-gemma4/
├── PROJECT_SPEC.md               # This master specification
├── .env.example                  # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ENABLE_THINKING
├── .gitignore
├── requirements.txt              # Local CPU RAG dependencies ONLY
├── README.md                     # Setup & run commands
├── configs/
│   └── prompt_contract.yaml      # Single source of truth for prompts, chunk tags & refusal string
├── data/
│   ├── raw_docs/                 # User drops real VLSI PDFs/.md/.v/.sdc here (git-ignored)
│   └── sample_docs/              # 2 tiny synthetic VLSI .md files for automated offline tests
├── storage/                      # Local Qdrant DB + BM25 index (git-ignored)
├── src/
│   ├── config.py                 # Pydantic settings loader (.env + prompt_contract.yaml)
│   ├── ingest.py                 # PyMuPDF4LLM + section-aware chunker -> Qdrant + BM25
│   ├── retriever.py              # Hybrid dense+BM25 RRF -> FlashRank top-4 reranker
│   ├── llm_client.py             # OpenAI SDK wrapper pointing to LLM_BASE_URL (temp=0.2)
│   ├── rag_pipeline.py           # Context builder -> LLM call -> citation/refusal post-check
│   ├── api.py                    # FastAPI app (/health, /ingest, /query)
│   └── ui.py                     # Streamlit chat UI with inline citations & source cards
├── eval/
│   ├── golden_eval.jsonl         # 60–100 frozen VLSI test queries (40–60 answerable, 20–40 unanswerable)
│   └── run_eval.py               # Replays exact saved chunks against active LLM; outputs scorecard
├── training/
│   ├── build_raft_dataset.py     # Mines real retriever distractors; enforces 65/15/20 RAFT split
│   ├── validate_dataset.py       # Checks schema, valid [Ck] cites, refusal string, zero doc leaks
│   ├── train_gemma4_e4b_kaggle.py# Plain Python Unsloth 4-bit QLoRA + train_on_responses_only
│   ├── export_gguf_kaggle.py     # 16-bit merge + Q4_K_M GGUF export to Hugging Face Hub
│   └── kernel-metadata.json      # Kaggle CLI script metadata (T4 GPU + Internet enabled)
└── tests/
    ├── test_ingest_and_chunk.py
    ├── test_retriever_hybrid.py
    ├── test_rag_contract.py
    └── test_dataset_validator.py
```

---

## 4. Locked RAG Prompt Contract & Data Schemas

### 4.1 Prompt Contract (`configs/prompt_contract.yaml`)
* **System Prompt:**
  > `"Answer strictly from the provided VLSI context. Cite every factual claim or formula using [C1], [C2], etc. If the retrieved context does not contain the answer, reply exactly: Insufficient context in the retrieved VLSI documents to answer this reliably."`
* **Chunk Wrapper Format:**
  `[C{i} | source: {doc_name}, p.{page}] {chunk_text}`
* **Exact Abstention String:**
  `Insufficient context in the retrieved VLSI documents to answer this reliably.`
* **Inference Parameters:**
  `temperature = 0.2`, `top_p = 0.9`, `extra_body = {"chat_template_kwargs": {"enable_thinking": False}}`

### 4.2 RAFT Training Row Schema (`raft_train.jsonl` / `raft_val.jsonl`)
* **Mixture:** 65% Single-Chunk Oracle + 2–3 real retriever distractors (shuffled), 15% Multi-Chunk Synthesis, 20% Unanswerable (distractors only $\rightarrow$ exact abstention string).
* **Split Rule:** 90% train / 10% validation grouped strictly by `doc_id` (zero overlap with `eval/golden_eval.jsonl`).

```json
{
  "doc_id": "STA_Guide.pdf",
  "sample_type": "single_oracle",
  "messages": [
    {"role": "system", "content": "<locked_system_prompt>"},
    {"role": "user", "content": "[C1 | source: STA_Guide.pdf, p.14] Setup slack equals Data Required Time minus Data Arrival Time.\n[C2 | source: DRC_Manual.pdf, p.8] Metal 1 minimum spacing is 0.14 um.\n\nQuestion: How is setup slack calculated?"},
    {"role": "assistant", "content": "Setup slack is calculated as Data Required Time minus Data Arrival Time [C1]."}
  ]
}
```

---

## 5. Phased Execution Roadmap & Verification Gates

### Phase 1: Base RAG Application (Owner: DeepSeek Harness)
1. Scaffold the repository, `.gitignore`, `requirements.txt`, `configs/prompt_contract.yaml`, and `.env.example`.
2. Build `src/ingest.py`, `src/retriever.py`, `src/llm_client.py`, `src/rag_pipeline.py`, `src/api.py`, and `src/ui.py`.
3. Add 2 small synthetic VLSI markdown files in `data/sample_docs/` and write offline `pytest` unit tests covering chunking, hybrid retrieval, and prompt/citation contracts.
* **Gate 1:** `pytest -q` passes 100% locally; ingestion works on `data/sample_docs/`; clean Git commit (`feat: phase 1 base vlsi rag pipeline`).

### Phase 2: Base Gemma 4 E4B Live Baseline (Owner: User + Antigravity)
1. User drops real VLSI PDFs into `data/raw_docs/` and runs ingestion.
2. Start Base `gemma-4-E4B-it` (`Q4_K_M`) via `llama-server` (local or free Kaggle/Colab T4) and set `LLM_BASE_URL` in `.env`.
3. Freeze `eval/golden_eval.jsonl` (30–60 real VLSI queries with saved retrieved chunks) and run `eval/run_eval.py` to record `baseline_results.json`.
* **Gate 2:** Baseline metrics logged (Citation Precision, Unanswerable Refusal Accuracy, False Refusal Rate, Unsupported-Claim Rate).

### Phase 3: RAFT Dataset & Kaggle T4 Fine-Tuning (Owner: Antigravity)
1. Run `training/build_raft_dataset.py` (500–1,200 clean rows using real retriever distractors) and verify with `training/validate_dataset.py`.
2. Push `training/train_gemma4_e4b_kaggle.py` via Kaggle CLI (`kaggle kernels push`):
   * **T4 Config:** `unsloth/gemma-4-E4B-it`, `load_in_4bit=True`, `finetune_vision_layers=False`, `r=16`, `lora_alpha=16`, `fp16=not bf16`, `optim="adamw_8bit"`, `lr=1e-4`, `max_grad_norm=0.3`, `train_on_responses_only`.
   * Run a **15-step smoke test** first (confirm VRAM $< 13.5\text{ GB}$, finite loss, single BOS token), then run **2–3 epochs** and push the best LoRA adapter to a private Hugging Face repo using `HF_TOKEN` from Kaggle Secrets.
* **Gate 3:** Validator passes with 0 leaks/invalid citations; full Kaggle run completes and uploads adapter to HF Hub.

### Phase 4: GGUF Export, A/B Evaluation & Swap (Owner: Antigravity)
1. Run `training/export_gguf_kaggle.py` to merge the LoRA adapter into 16-bit weights and export `Q4_K_M` GGUF.
2. Point `LLM_MODEL` in `.env` to the fine-tuned `Q4_K_M` GGUF and re-run `eval/run_eval.py` on the exact same frozen `golden_eval.jsonl` chunks.
* **Gate 4:** Fine-tuned RAFT model beats Base E4B on Citation Precision and Refusal Accuracy ($\ge 90\%$ refusal, $\le 5\%$ false refusal) without technical regressions, and streams cleanly in `src/ui.py`.