# Launch the MedGuard 2.0 demo (FastAPI backend + web UI) on http://127.0.0.1:8000
# Usage:  powershell -ExecutionPolicy Bypass -File .\start_app.ps1   [-Port 8000]
param([int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Error "No .venv found. Run .\reproduce.ps1 -SetupOnly first (see README)."; exit 1 }
if (-not (Test-Path "artifacts\gate.joblib")) { Write-Error "artifacts\gate.joblib missing. Run .\reproduce.ps1 first."; exit 1 }
Write-Host "MedGuard 2.0 -> http://127.0.0.1:$Port  (model loads in ~10-30 s; status pill turns green when ready)"
Start-Process "http://127.0.0.1:$Port" | Out-Null
& $py -m uvicorn api.server:app --host 127.0.0.1 --port $Port
