# Reproduce MedGuard 2.0 end to end on Windows.
#   powershell -ExecutionPolicy Bypass -File .\reproduce.ps1              # full pipeline
#   powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SetupOnly   # venv + deps only
#   powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -Cpu         # CPU-only PyTorch
# Every step is resumable: downloads and embedding caches are reused when present.
param([switch]$SetupOnly, [switch]$Cpu, [int[]]$Seeds = @(0, 1, 2, 3, 4))
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name (exit $LASTEXITCODE)" }
}

if (-not (Test-Path $py)) {
    Step "create venv (Python 3.11)" { py -3.11 -m venv .venv }
    Step "upgrade pip" { & $py -m pip install --upgrade pip }
    if ($Cpu) { Step "install torch (CPU)" { & $py -m pip install torch torchvision } }
    else { Step "install torch (CUDA 12.4)" { & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 } }
    Step "install requirements" { & $py -m pip install -r requirements.txt }
}
Step "check torch / open_clip" { & $py -c "import torch, open_clip; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'open_clip', open_clip.__version__)" }
if ($SetupOnly) { exit 0 }

Step "01 download + prepare SLAKE"       { & $py scripts/01_prepare_slake.py }
Step "02 BiomedCLIP embeddings"          { & $py scripts/02_embed.py }
Step "03 splits + pairs (seeds $Seeds)"  { & $py scripts/03_build_dataset.py --seeds $Seeds }
Step "04 train + evaluate"               { & $py scripts/04_train_evaluate.py --seeds $Seeds }
Step "05 figures"                        { & $py scripts/05_figures.py }
Step "06 demo examples, OOD, latency"    { & $py scripts/06_demo_and_latency.py }
Step "07 external MedVH (optional)"      { & $py scripts/07_external_medvh.py }
Step "08 text-safety data"               { & $py scripts/08_prepare_text_safety.py }
Step "09 text-safety models"             { & $py scripts/09_train_text_safety.py --finetune }
Step "10 routing evaluation"             { & $py scripts/10_eval_routing.py }
Step "11 comparison (gate level; add --execute for model calls)" { & $py scripts/11_compare_downstream.py }
Step "tests"                             { & $py -m pytest -q }
Write-Host "`nDone. Results in .\results, model in .\artifacts. Launch the app with .\start_app.ps1" -ForegroundColor Green
