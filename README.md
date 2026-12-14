# vlsi-rag-gemma4

VLSI RAG Chatbot with Gemma 4 E4B (Base $\rightarrow$ RAFT Fine-Tuned). 100% Free & Open-Source. Local CPU app + free Kaggle/Colab T4 GPU for training.

## Quick Start

### 1. Install dependencies
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Ingest sample docs
```powershell
.venv\Scripts\python.exe -c "
from src.ingest import ingest
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
c = QdrantClient(':memory:'); e = TextEmbedding()
print('chunks:', ingest(['data/sample_docs/ssta_guide.md','data/sample_docs/drc_manual.md'], client=c, embed_fn=lambda t: list(e.embed(t))))
"
```

### 3. Run tests
```powershell
.venv\Scripts\python.exe -m pytest -q
```

### 4. Start API
```powershell
.venv\Scripts\uvicorn.exe src.api:app --reload --port 8000
```

### 5. Start UI
```powershell
.venv\Scripts\streamlit.exe run src/ui.py
```

## Baseline Eval (Base Gemma 4 E4B Q4_K_M)

Start `llama-server` (no LoRA):
```powershell
C:\Users\91846\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe -m models\gemma-4-E4B-it-Q4_K_M.gguf -c 4096 --host 127.0.0.1 --port 8080 -np 1 --reasoning off
```

Run eval:
```powershell
.venv\Scripts\python.exe eval/run_eval.py --input eval/golden_eval_real.jsonl --output eval/baseline_real_v2_results.json
```

Stop `llama-server` after to release RAM.

## RAFT v2 vs. Base v2 (verified scorecard)

Start `llama-server` with LoRA adapter:
```powershell
C:\Users\91846\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe -m models\gemma-4-E4B-it-Q4_K_M.gguf --lora models\vlsi-gemma4-e4b-raft-v2-lora-f16.gguf -c 4096 --host 127.0.0.1 --port 8080 -np 1 --reasoning off
```

Run comparison eval:
```powershell
.venv\Scripts\python.exe eval/run_eval.py --input eval/golden_eval_real.jsonl --output eval/raft_v2_real_results.json --compare eval/baseline_real_v2_results.json
```

### Verified Scorecard (40 rows: 28 answerable, 12 unanswerable)

| Metric | Base v2 | RAFT v2 | Delta |
|---|---|---|---|
| refusal_accuracy | 1.0 | 1.0 | 0.0 |
| false_refusal_rate | 0.0357 | 0.0357 | 0.0 |
| valid_citation_precision | 1.0 | 1.0 | 0.0 |
| gold_citation_precision | 0.2903 | 0.8889 | +0.5986 |
| gold_citation_recall | 0.3214 | 0.8571 | +0.5357 |
| uncited_answer_rate | 0.037 | 0.0 | -0.037 |
| median_latency_s | 10.5093 | 8.1112 | -2.3981 |

## Kaggle T4 Fine-Tuning

Push the training script via Kaggle CLI:
```powershell
kaggle kernels push -p training
```

The script (`training/train_gemma4_e4b_kaggle.py`) uses unsloth 4-bit QLoRA (`r=16`, `lora_alpha=16`, `load_in_4bit=True`, `finetune_vision_layers=False`, `train_on_responses_only` with Gemma 4 `<|turn>` markers). `--smoke-test` runs 15 steps; `--full-run` runs 2 epochs; `--export-lora-gguf` converts the adapter to GGUF.

## Artifact Hygiene

`.gitignore` excludes: `.env`, `.venv/`, `__pycache__/`, `storage/`, `outputs/`, `models/`, `*.gguf`, `*.safetensors`, `*.bin`, `data/raw_docs/*`, `eval/*.log`, `eval/*.pid`, `eval/*_real*`, `training/*_real.jsonl`.
