# VLSI RAG Chatbot with Gemma 4 E4B (Base → RAFT Fine-Tuned)

> **A 100% free, open-source VLSI Retrieval-Augmented Generation (RAG) chatbot** built from scratch on Base `gemma-4-E4B-it`, then fine-tuned via 4-bit QLoRA RAFT on Kaggle T4. No paid APIs, no Docker, no PyTorch locally — local CPU serving with `llama-server` + FastAPI + Streamlit.

**Tags:** `vlsicad` `rag` `gemma-4` `unsloth` `qlora` `raft` `llama-server` `fastapi` `streamlit` `qdrant` `flashrank` `fastembed` `kaggle` `t4-gpu` `citations` `hallucination-resistance` `vlsi-design` `eda`

---

## About

**VLSI RAG Chatbot with Gemma 4 E4B** is an end-to-end retrieval-augmented generation system purpose-built for VLSI/EDA domain knowledge. It ingests VLSI design documents (PDF, Markdown, Verilog, SDC), chunks them intelligently, retrieves relevant passages via hybrid dense+BM25 search with FlashRank reranking, and generates grounded answers with inline `[Ck]` citations.

The project follows a **Base → RAFT Fine-Tuned** progression:

1. **Base `gemma-4-E4B-it-Q4_K_M`** — establishes a clean citation baseline on the frozen golden eval set
2. **RAFT v4 Fine-Tune** — 4-bit QLoRA on Kaggle T4 trained on 250 contrastive rows (200 baseline + 50 hard same-document distractors), exported as `vlsi-gemma4-e4b-raft-v4-lora-f16.gguf` (69.8 MB)

**Key results (40-row golden eval set):** Gold citation precision `0.9231` (+0.0342 over RAFT v2), recall `0.8929` (+0.0357 over RAFT v2), refusal accuracy `1.0`, uncited answer rate `0.0`.

---

## Repository Structure

```text
vlsi-rag-gemma4/
├── .env.example                  # LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ENABLE_THINKING
├── .gitignore                    # Artifact hygiene
├── README.md                     # This file
├── configs/
│   └── prompt_contract.yaml      # System prompt, chunk tags, abstention string
├── data/
│   ├── raw_docs/                 # Drop real VLSI PDFs/.md/.v/.sdc here (git-ignored)
│   └── sample_docs/              # Synthetic VLSI docs for offline tests
├── models/                       # Local GGUF models (git-ignored)
├── outputs/                      # Training artifacts (git-ignored)
├── scripts/
│   └── start_local_rag.ps1       # llama-server + FastAPI launcher (PowerShell)
├── src/
│   ├── config.py                 # Pydantic settings loader (.env + contract yaml)
│   ├── ingest.py                 # PyMuPDF4LLM chunker → Qdrant + BM25
│   ├── retriever.py              # Hybrid dense+BM25 RRF → FlashRank top-4
│   ├── llm_client.py             # OpenAI-compatible LLM client wrapper
│   ├── rag_pipeline.py           # Context builder → LLM → citation/refusal post-check
│   ├── api.py                    # FastAPI app (/health, /ingest, /query)
│   └── ui.py                     # Streamlit chat UI with citations & source cards
├── eval/
│   ├── run_eval.py               # Offline-safe eval harness (--rescore, --compare)
│   └── golden_eval_real.jsonl    # 40-row frozen golden eval (gitignored)
├── training/
│   ├── generate_seed_qa_v4.py    # Hard same-doc distractor generator (250 rows)
│   ├── validate_dataset.py       # Schema/citation/refusal/leak validator
│   ├── train_gemma4_e4b_kaggle.py# Unsloth 4-bit QLoRA for Kaggle T4
│   ├── export_gguf_kaggle.py     # 16-bit merge → Q4_K_M GGUF export
│   ├── kernel-metadata.json      # Kaggle kernel metadata (T4 GPU)
│   └── dataset-metadata.json     # Kaggle dataset metadata (CC0-1.0)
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

The diagram below shows the full data flow from user query through retrieval, LLM generation, and citation-verified answer:

```mermaid
flowchart TD
    %% User Layer
    U[👤 User] --> UI[Streamlit UI<br/>src/ui.py]
    UI --> API[FastAPI<br/>src/api.py]

    %% API Layer
    API --> INGEST[POST /ingest<br/>Document Ingestion]
    API --> QUERY[POST /query<br/>RAG Query]

    %% Ingestion Path
    INGEST --> SRC[Source Documents<br/>data/raw_docs/]
    SRC --> ING[PyMuPDF4LLM Parser<br/>src/ingest.py]
    ING --> CHK[Section-Aware Chunking]
    CHK --> VEC[Qdrant Vector DB<br/>storage/qdrant_db/]
    CHK --> BM25[BM25 Index<br/>storage/bm25.pkl]

    %% Query Path
    QUERY --> RET[Hybrid Retriever<br/>src/retriever.py]
    RET --> DENSE[Dense Search<br/>FastEmbed bge-small-en-v1.5]
    RET --> SPARSE[Sparse Search<br/>rank-bm25 BM25Okapi]
    DENSE --> RRF[RRF Fusion<br/>rrf_k=60, top-15]
    SPARSE --> RRF
    RRF --> RANK[FlashRank Reranker<br/>ms-marco-MiniLM-L-12-v2]
    RANK --> TOP4[Top-4 Chunks]

    %% LLM Path
    TOP4 --> PIPE[RAG Pipeline<br/>src/rag_pipeline.py]
    PIPE --> CTX[Context Builder<br/>[Ck] chunk tags]
    CTX --> LLM[LLM Client<br/>src/llm_client.py]
    LLM --> |HTTP /v1/chat/completions| SERVER[llama-server<br/>127.0.0.1:8080]
    SERVER --> |gemma-4-E4B-it-Q4_K_M.gguf| BASE[Base Model]
    SERVER --> |vlsi-gemma4-e4b-raft-v4-lora-f16.gguf| LORA[RAFT v4 LoRA Adapter]
    BASE -.-> |merged at serve time| LORA

    %% Response Path
    LLM --> POST[Citation/Refusal Post-Check]
    POST --> ANS[Answer + [Ck] Citations<br/>Refusal: exact abstention string]
    ANS --> UI

    %% Styling
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px
    classDef api fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef retriever fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    classDef llm fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    classDef server fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    class API,INGEST,QUERY api
    class RET,RRF,RANK,TOP4 retriever
    class PIPE,CTX,LLM,POST,ANS llm
    class SERVER,BASE,LORA server
```

### Component Detail

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **UI** | Streamlit | Chat interface with inline citations and source cards |
| **API** | FastAPI | REST endpoints: `/health`, `/ingest`, `/query` |
| **Ingestion** | PyMuPDF4LLM | PDF/Markdown/Verilog/SDC parsing + section-aware chunking |
| **Vector Store** | Qdrant (local disk) | Dense vector similarity search |
| **Sparse Search** | rank-bm25 | BM25 keyword search |
| **Fusion** | RRF (Reciprocal Rank Fusion) | `rrf_k=60`, hybrid limit 15 |
| **Reranking** | FlashRank | `ms-marco-MiniLM-L-12-v2`, top-4 rerank |
| **Embeddings** | FastEmbed | `BAAI/bge-small-en-v1.5` ONNX |
| **LLM Server** | llama-server | GGUF inference with `--no-repack` for 16 GB RAM |
| **Base Model** | `gemma-4-E4B-it-Q4_K_M` | 4.7 GB GGUF, temperature 0.2 |
| **LoRA Adapter** | `vlsi-gemma4-e4b-raft-v4-lora-f16` | 69.8 MB, 516 tensors |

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
|--------|----------|---------|---------|-----------|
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

### Regressions (tracked for v5)

| Row ID | Gold | v2 | v4 | Issue |
|--------|------|----|----|-------|
| `de2dc0e88ddd` | [C4] | [C1] | refused | New false refusal |
| `ea930c897306` | [C2] | [C2] | uncited | New uncited answer |

These two regressions do not negate the overall gains in citation precision/recall.

---

## Kaggle T4 Fine-Tuning (RAFT v4)

### Training Pipeline

```powershell
kaggle kernels push -p training
```

The script (`training/train_gemma4_e4b_kaggle.py`) uses unsloth 4-bit QLoRA:

- `unsloth/gemma-4-E4B-it`, `load_in_4bit=True`, `finetune_vision_layers=False`
- `r=16`, `lora_alpha=16`, `fp16=not bf16`, `max_grad_norm=0.3`, `optim="adamw_8bit"`, `lr=1e-4`
- `get_chat_template(tokenizer, chat_template="gemma-4")` — **NEVER `"llama-3"`**
- `train_on_responses_only` with Gemma 4 `<|turn>user\n` / `<|turn>model\n` markers
- CLI flags: `--smoke-test` (15 steps), `--full-run` (2 epochs), `--export-lora-gguf` (Q4_K_M GGUF)

### GGUF Export & Local Serving

`training/export_gguf_kaggle.py` merges the LoRA adapter into 16-bit weights and exports `Q4_K_M` GGUF (`vlsi-gemma4-e4b-raft-v4-lora-f16.gguf`, **69.8 MB**, **516 tensors**). Served locally via `llama-server` with `--no-repack` to avoid allocating an extra ~2.3 GB CPU_REPACK buffer on a 16 GB RAM machine.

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
git log -1 --oneline      # Shows latest commit
git status -s             # Clean
```

---

## License

100% Free & Open-Source. No paid APIs, no Docker, no paid APIs. Local CPU app + free Kaggle/Colab T4 GPU for training.