# VLSI RAG Chatbot with Gemma 4 E4B (Base $\rightarrow$ RAFT Fine-Tuned)

**Project Name:** VLSI RAG Chatbot with Gemma 4 E4B (Base $\rightarrow$ RAFT Fine-Tuned)  
**Cost Target:** 100% Free & Open-Source (Local CPU app + Free Kaggle/Colab T4 GPU for training)  
**Primary Goal:** Build a reliable, verifiable VLSI Retrieval-Augmented Generation (RAG) chatbot from scratch using **Base `gemma-4-E4B-it`** first to establish a clean baseline, then fine-tune it via **4-bit QLoRA RAFT** on Kaggle T4 and swap it in via a single `.env` change to prove measurable improvements in citation accuracy and hallucination resistance.

---

## Repository Structure

```text
vlsi-rag-gemma4/
├── PROJECT_SPEC.md               # Master project specification (Phase 1-4 roadmap)
├── .env.example                  # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ENABLE_THINKING
├── .gitignore                    # Artifact hygiene (.env, .venv/, storage/, outputs/, models/, training/*_real*, eval/*_real*, *.gguf, etc.)
├── requirements.txt              # Local CPU RAG dependencies ONLY (no PyTorch/transformers/Unsloth)
├── README.md                     # This file
├── configs/
│   └── prompt_contract.yaml      # Single source of truth for prompts, chunk tags & refusal string
├── data/
│   ├── raw_docs/                 # User drops real VLSI PDFs/.md/.v/.sdc here (git-ignored)
│   └── sample_docs/              # 2 tiny synthetic VLSI .md files for automated offline tests
├── storage/                      # Local Qdrant DB + BM25 index (git-ignored)
├── outputs/                      # Training/export artifacts (git-ignored)
├── models/                       # Local GGUF model files (git-ignored)
├── scripts/
│   └── start_local_rag.ps1       # Starts/stops llama-server (--no-repack) + FastAPI uvicorn
├── src/
│   ├── config.py                 # Pydantic settings loader (.env + prompt_contract.yaml)
│   ├── ingest.py                 # PyMuPDF4LLM + section-aware chunker -> Qdrant + BM25
│   ├── retriever.py              # Hybrid dense+BM25 RRF -> FlashRank top-4 reranker
│   ├── llm_client.py             # OpenAI SDK wrapper pointing to LLM_BASE_URL (temp=0.2)
│   ├── rag_pipeline.py           # Context builder -> LLM call -> citation/refusal post-check
│   ├── api.py                    # FastAPI app (/health, /ingest, /query)
│   └── ui.py                     # Streamlit chat UI with inline citations & source cards
├── eval/
│   ├── golden_eval.jsonl         # 60-100 frozen VLSI test queries (40-60 answerable, 20-40 unanswerable)
│   ├── eval/run_eval.py          # Replays exact saved chunks against active LLM; outputs scorecard
│   └── eval/golden_eval_real.jsonl # 40-row frozen golden evaluation set (gitignored)
├── training/
│   ├── build_raft_dataset.py     # Mines real retriever distractors; enforces 65/15/20 RAFT split
│   ├── validate_dataset.py       # Checks schema, valid [Ck] cites, refusal string, zero doc leaks
│   ├── train_gemma4_e4b_kaggle.py# Plain Python Unsloth 4-bit QLoRA + train_on_responses_only
│   ├── export_gguf_kaggle.py     # 16-bit merge + Q4_K_M GGUF export to Hugging Face Hub
│   ├── kernel-metadata.json      # Kaggle CLI script metadata (T4 GPU + Internet enabled)
│   └── raft_train_v4_real.jsonl  # 250 merged training rows (200 v2 + 50 v4 hard rows, gitignored)
└── tests/
    ├── test_ingest_and_chunk.py
    ├── test_retriever_hybrid.py
    ├── test_rag_contract.py
    ├── test_eval_harness.py
    ├── test_training_script_static.py
    ├── test_dataset_validator.py
    ├── test_ingest_cli.py
    ├── test_llm_client.py
    ├── test_rag_pipeline.py
    ├── test_seed_qa_v4.py
    └── test_seed_validator.py
```

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                        Client / Caller                            |
+---------------------------------+---------------------------------+
|                                 | HTTP POST /query                  |
|                                 v                                 |
+-------------------------------------------------------------------+
|                    FastAPI service (src/api.py)                   |
|  +------------------------+     +------------------------------+  |
|  |  Hybrid Retriever      | --> | RAG pipeline (src/rag_pipeline)|  |
|  |  Dense + BM25 RRF +    |     | Context builder -> LLM call  |  |
|  |  FlashRank rerank      |     | -> citation/refusal post-check |  |
|  +------------------------+     +------------------------------+  |
+---------------------------------|---------------------------------+
                                  | HTTP /v1/chat/completions
                                  v
+-------------------------------------------------------------------+
|              llama-server.exe (127.0.0.1:8080, --no-repack)       |
|  Base model: gemma-4-E4B-it-Q4_K_M.gguf (4.7 GB)                |
|  LoRA adapter: vlsi-gemma4-e4b-raft-v4-lora-f16.gguf (69.8 MB)   |
+-------------------------------------------------------------------+
```

---

## How the Model Is Trained (RAFT v4)

### 1. Dataset Build (`training/generate_seed_qa_v4.py`)

* Starts from the 200-row Base RAG training set (`training/raft_train_real.jsonl`) and adds **50 hard same-document distractor rows** -> **250 total training rows**.
* Positive rate: **75% answerable / 25% unanswerable** (no additional refusal rows, so refusal accuracy stays clean at `1.0`).
* Rotates oracle chunk positions across `[C1]`–`[C4]` to prevent position bias.
* Distractors come from the same document (top-k BM25/hybrid search) to force citation discrimination on near-duplicate spans.
* Exports `training/raft_train_v4_real.jsonl` (250 rows), `training/raft_val_real.jsonl` (27 rows).

### 2. Dataset Validation (`training/validate_dataset.py`)

* Checks schema: 3-message chat rows (`system` / `user` / `assistant`).
* Checks 100% cited `[Ck]` tokens exist in user prompt (`1 <= k <= n`).
* Checks exact abstention string on unanswerable rows.
* Checks zero `doc_id` overlap across train/val/`eval/golden_eval_real.jsonl`.
* Checks token-length ceiling (`< 2000` chars for user prompt).
* **`pytest -q` passes 103 tests, 1 skipped.**

### 3. Fine-Tuning (`training/train_gemma4_e4b_kaggle.py`) - Runs on Kaggle T4 GPU

* `unsloth/gemma-4-E4B-it`, `load_in_4bit=True`, `finetune_vision_layers=False`.
* `r=16`, `lora_alpha=16`, `fp16=not bf16`, `max_grad_norm=0.3`, `optim="adamw_8bit"`, `lr=1e-4`.
* `get_chat_template(tokenizer, chat_template="gemma-4")` — **NEVER `"llama-3"`**.
* `train_on_responses_only` with Gemma 4 `<|turn>user\n` / `<|turn>model\n` markers.
* CLI flags: `--smoke-test` (15 steps), `--full-run` (2 epochs), `--export-lora-gguf` (Q4_K_M GGUF), `--hf-repo-id`.

### 4. GGUF Export & Local Serving

* `training/export_gguf_kaggle.py` merges LoRA adapter into 16-bit weights + exports `Q4_K_M` GGUF (`vlsi-gemma4-e4b-raft-v4-lora-f16.gguf`, **69.8 MB**, **516 tensors**).
* Served locally via `llama-server` with `--no-repack` to avoid allocating an extra **~2.3 GB** CPU_REPACK buffer on a 16 GB RAM machine.
* `scripts/start_local_rag.ps1` starts `llama-server` + `uvicorn src.api:app`.

---

## Quick Start & Verification

### 1. Install Dependencies

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

**Expected:** `103 passed, 1 skipped` (1 skipped = `live_server` marker).

### 3. Ingest Documents

Drop real VLSI PDFs / `.md` / `.v` / `.sdc` into `data/raw_docs/` (git-ignored), then:

```powershell
.venv\Scripts\python.exe -m src.ingest --paths data/raw_docs/*.pdf data/raw_docs/*.md data/raw_docs/*.v data/raw_docs/*.sdc
```

### 4. Start llama-server + FastAPI

```powershell
.\scripts\start_local_rag.ps1
```

This starts `llama-server` with `gemma-4-E4B-it-Q4_K_M.gguf` + `vlsi-gemma4-e4b-raft-v4-lora-f16.gguf` (`--no-repack`) on port `8080`, then starts `uvicorn src.api:app --host 127.0.0.1 --port 8000`.

Verify:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/health"    # llama-server
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"   # FastAPI
```

### 5. Query the RAG (once API is running)

```powershell
.venv\Scripts\python.exe -c "
from src.api import app
from fastapi.testclient import TestClient
c = TestClient(app)
print(c.post('/query', json={'question': 'How is setup slack calculated?'}).json())
"
```

### 6. Stop Services

```powershell
.\scripts\start_local_rag.ps1 -Stop
```

---

## Evaluation Results (RAFT v4 vs Base Gemma 4 E4B Q4_K_M)

**40-row golden eval set (`eval/golden_eval_real.jsonl`): 28 answerable, 12 unanswerable**

| Metric | Base E4B | RAFT v2 | RAFT v4 | Δ (v2→v4) |
|--------|----------|---------|-------|
| Rows | 40 | 40 | 40 | — |
| Answerable | 28 | 28 | 28 | — |
| Unanswerable | 12 | 12 | 12 | — |
| Refusal Accuracy | 1.0 | 1.0 | **1.0** | 0.0 |
| False Refusal Rate | 0.0357 | 0.0357 | **0.0714** | +0.0357 |
| Valid Citation Precision | 1.0 | 1.0 | **1.0** | 0.0 |
| Gold Citation Precision | 0.8889 | 0.8889 | **0.9231** | **+0.0342** |
| Gold Citation Recall | 0.8571 | 0.8571 | **0.8929** | **+0.0357** |
| Uncited Answer Rate | 0.037 | 0.0 | **0.0** | 0.0 |
| Median Latency (s) | 10.5093 | 8.1112 | **9.4042** | +1.29 |

### Target Rows Fixed in RAFT v4

| Row ID | Gold | RAFT v2 | RAFT v4 | Fixed? |
|--------|------|---------|---------|--------|
| `row12_a9d16743a133` | [C2] | [] (refused) | [C2] | ✅ |
| `row17_95f0ef8d1dcf` | [C4] | [C2] ❌ | [C4] ✅ | ✅ |
| `row14_d77790331e00` | [C1] | [C1] | [C1] | No change |
| `row11_b88334c3799f` | [C1] | [C2] | [C1] | ✅ |

### Regressions (RAFT v4 vs Base E4B, tracked for v5)

| Row ID | Gold | v2 | v4 | Issue |
|--------|------|----|----|-------|
| `de2dc0e88ddd` | [C4] | [C1] | refused | New false refusal |
| `ea930c897306` | [C2] | [C2] | uncited | New uncited answer |

These two regressions are tracked for RAFT v5; they do not negate the overall gains in citation precision/recall.

---

## Kaggle T4 Fine-Tuning

### Push Training Script

```powershell
kaggle kernels push -p training
```

The script (`training/train_gemma4_e4b_kaggle.py`) uses unsloth 4-bit QLoRA (`r=16`, `lora_alpha=16`, `load_in_4bit=True`, `finetune_vision_layers=False`, `train_on_responses_only` with Gemma 4 `<|turn>` markers). `--smoke-test` runs 15 steps; `--full-run` runs 2 epochs; `--export-lora-gguf` converts the adapter to GGUF.

### Kaggle CLI Push Command

```powershell
kaggle kernels push -p training
```

The script pushes `training/train_gemma4_e4b_kaggle.py` + `training/kernel-metadata.json` to Kaggle, trains on T4 GPU, exports `Q4_K_M` GGUF.

---

## Artifact Hygiene

`.gitignore` excludes:

* `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `*.pyo`
* `storage/`, `outputs/`, `models/`
* `*.gguf`, `*.safetensors`, `*.bin`
* `data/raw_docs/*`
* `.kaggle/`, `.DS_Store`, `.idea/`, `.vscode/`
* `eval/*.log`, `eval/*.pid`, `eval/*_real*`, `training/*_real.jsonl`

### Commit & Tag `v1.0.0`

```powershell
git status -s
git add README.md configs/prompt_contract.yaml src/ tests/ training/ scripts/ .env.example
git commit -m "docs(release): finalize v1.0.0 architecture, RAFT v4 training pipeline & eval results"
git tag -a v1.0.0 -m "v1.0.0: VLSI RAG with Gemma 4 E4B + RAFT v4 LoRA"
git push origin HEAD --tags
```

Verification:

```powershell
git tag -l                # Shows: v1.0.0
git log -1 --oneline      # Shows: chore(release): finalize RAFT v4 eval + start script
git status -s             # Clean (only untracked eval/*_real* gitignored artifacts)
```

---

## License

100% Free & Open-Source. No paid APIs, no Docker, no paid APIs. Local CPU app + free Kaggle/Colab T4 GPU for training.