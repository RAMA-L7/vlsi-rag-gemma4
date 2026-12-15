# VLSI RAG Local Startup Script
# Starts llama-server (:8080) + uvicorn FastAPI (:8000) for local RAG inference.

param(
    [switch]$Stop
)

$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ROOT_DIR = Split-Path -Parent $SCRIPT_DIR
$MODEL_GGUF = Join-Path $ROOT_DIR "models\gemma-4-E4B-it-Q4_K_M.gguf"
$LORA_GGUF  = Join-Path $ROOT_DIR "models\vlsi-gemma4-e4b-raft-v2-lora-f16.gguf"
$LLAMA_SERVER = "C:\Users\91846\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe"

$LLAMA_PID_FILE = Join-Path $SCRIPT_DIR ".llama-server.pid"
$UVICORN_PID_FILE = Join-Path $SCRIPT_DIR ".uvicorn.pid"

function Stop-Processes {
    foreach ($pidFile in @($LLAMA_PID_FILE, $UVICORN_PID_FILE)) {
        if (Test-Path $pidFile) {
            $pid = Get-Content $pidFile
            try {
                Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
            } catch {}
            Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
        }
    }
    # Also kill any lingering uvicorn/llama-server on our ports
    Get-Process -Name "uvicorn" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}

if ($Stop) {
    Write-Host "Stopping llama-server and uvicorn..."
    Stop-Processes
    Write-Host "Stopped."
    exit 0
}

Write-Host "Starting VLSI RAG local stack..."

# Start llama-server
Write-Host "Starting llama-server on 127.0.0.1:8080..."
$llamaProc = Start-Process -FilePath $LLAMA_SERVER `
    -ArgumentList "-m $MODEL_GGUF --lora $LORA_GGUF -c 4096 --host 127.0.0.1 --port 8080 -np 1 --reasoning off" `
    -WindowStyle Minimized -PassThru
$llamaProc.Id | Out-File $LLAMA_PID_FILE

# Wait for llama-server health
Write-Host "Waiting for llama-server to be ready..."
for ($i = 0; $i -lt 60; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            Write-Host "llama-server ready."
            break
        }
    } catch {}
    Start-Sleep -Seconds 1
}

# Start uvicorn
Write-Host "Starting FastAPI uvicorn on 127.0.0.1:8000..."
$uvicornProc = Start-Process -FilePath (Join-Path $ROOT_DIR ".venv\Scripts\uvicorn.exe") `
    -ArgumentList "src.api:app --host 127.0.0.1 --port 8000" `
    -WorkingDirectory $ROOT_DIR `
    -WindowStyle Minimized -PassThru
$uvicornProc.Id | Out-File $UVICORN_PID_FILE

# Wait for FastAPI health
Write-Host "Waiting for FastAPI to be ready..."
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            Write-Host "FastAPI ready."
            break
        }
    } catch {}
    Start-Sleep -Seconds 1
}

Write-Host ""
Write-Host "VLSI RAG local stack is running:"
Write-Host "  LLM (llama-server): http://127.0.0.1:8080"
Write-Host "  API (uvicorn):      http://127.0.0.1:8000"
Write-Host ""
Write-Host "To stop:  .\scripts\start_local_rag.ps1 -Stop"
