#!/usr/bin/env pwsh
# =============================================================================
# scripts/start_local_rag.ps1
#
# Local RAG stack launcher for Windows.
#   Default (no switch): starts llama-server on 127.0.0.1:8080 and uvicorn on
#     127.0.0.1:8000, polling /health until ready.
#   -Stop: cleanly stops both processes.
#
# Paths are repo-relative; run from the repo root.
# =============================================================================

[CmdletBinding()]
param(
    [switch]$Stop
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$LlamaExe = "C:\Users\91846\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe"
$ModelFile = Join-Path $RepoRoot "models\gemma-4-E4B-it-Q4_K_M.gguf"
$LoraFile  = Join-Path $RepoRoot "models\vlsi-gemma4-e4b-raft-v4-lora-f16.gguf"
$UvicornExe = Join-Path $RepoRoot ".venv\Scripts\uvicorn.exe"
$AppModule = "src.api:app"

$LlamaPort = 8080
$ApiPort   = 8000
$HealthUrl = "http://127.0.0.1:$LlamaPort/health"

function Test-PortOpen {
    param([int]$Port)
    $socket = New-Object System.Net.Sockets.TcpClient
    try {
        $connect = $socket.BeginConnect("127.0.0.1", $Port, $null, $null)
        $wait = $connect.AsyncWaitHandle.WaitOne(100, $false)
        if ($socket.Connected -and $wait) { return $true }
        return $false
    } catch {
        return $false
    } finally {
        $socket.Close()
    }
}

function Start-LlamaServer {
    if (Test-PortOpen -Port $LlamaPort) {
        Write-Host "llama-server already listening on 127.0.0.1:$LlamaPort" -ForegroundColor Green
        return
    }

    if (-not (Test-Path $LlamaExe)) {
        Write-Error "llama-server.exe not found at $LlamaExe"
    }
    if (-not (Test-Path $ModelFile)) {
        Write-Error "model file not found at $ModelFile"
    }

    if (-not (Test-Path $LoraFile)) {
        Write-Error "LoRA file not found at $LoraFile"
    }

    Write-Host "Starting llama-server on 127.0.0.1:$LlamaPort ..." -ForegroundColor Cyan
    Start-Process -FilePath $LlamaExe -ArgumentList @(
        "-m", "`"$ModelFile`"",
        "--lora", "`"$LoraFile`"",
        "-c", "4096",
        "--host", "127.0.0.1",
        "--port", $LlamaPort,
        "-np", "1",
        "--reasoning", "off",
        "--no-repack"
    ) -WindowStyle Hidden

    $timeout = [DateTime]::Now.AddSeconds(120)
    while ([DateTime]::Now -lt $timeout) {
        Start-Sleep -Seconds 2
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -Method GET -TimeoutSec 3 -ErrorAction Stop
            if ($resp.StatusCode -eq 200) {
                Write-Host "llama-server ready on 127.0.0.1:$LlamaPort" -ForegroundColor Green
                return
            }
        } catch {
            # Server still starting; keep polling
        }
    }
    Write-Error "llama-server did not become healthy at $HealthUrl within 120 seconds"
}

function Start-Uvicorn {
    if (Test-PortOpen -Port $ApiPort) {
        Write-Host "uvicorn already listening on 127.0.0.1:$ApiPort" -ForegroundColor Green
        return
    }

    if (-not (Test-Path $UvicornExe)) {
        Write-Error "uvicorn.exe not found at $UvicornExe"
    }

    Write-Host "Starting uvicorn on 127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
    Start-Process -FilePath $UvicornExe -ArgumentList @(
        $AppModule,
        "--host", "127.0.0.1",
        "--port", $ApiPort
    ) -WindowStyle Hidden -WorkingDirectory $RepoRoot

    Start-Sleep -Seconds 3
    Write-Host "uvicorn started on 127.0.0.1:$ApiPort" -ForegroundColor Green
}

function Stop-Processes {
    $stopped = $false
    foreach ($procName in @("uvicorn", "llama-server")) {
        $procs = Get-Process -Name $procName -ErrorAction SilentlyContinue
        foreach ($p in $procs) {
            try {
                Write-Host "Stopping $procName (PID $($p.Id)) ..." -ForegroundColor Yellow
                $p.CloseMainWindow() | Out-Null
                Start-Sleep -Seconds 2
                if (-not $p.HasExited) {
                    $p.Kill()
                }
                $stopped = $true
            } catch {
                Write-Warning "Could not stop $procName (PID $($p.Id)): $_"
            }
        }
    }
    if ($stopped) {
        Write-Host "Local RAG stack stopped." -ForegroundColor Green
    } else {
        Write-Host "No matching processes found to stop." -ForegroundColor Gray
    }
}

# =============================================================================
# Entry point
# =============================================================================
if ($Stop) {
    Stop-Processes
    exit 0
}

Start-LlamaServer
Start-Uvicorn

Write-Host "`nLocal RAG stack is up:" -ForegroundColor Green
Write-Host "  llama-server : http://127.0.0.1:$LlamaPort/health" -ForegroundColor Gray
Write-Host "  FastAPI API  : http://127.0.0.1:$ApiPort/docs"   -ForegroundColor Gray
Write-Host "`nTo stop:  .\scripts\start_local_rag.ps1 -Stop" -ForegroundColor Gray
