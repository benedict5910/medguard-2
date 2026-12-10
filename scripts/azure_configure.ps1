# Give the Azure app its secrets, open it to the internet, then test it. Run again to rotate a key or code.
#   .\scripts\azure_configure.ps1 [-NewCode] [-Az <path to az or to the python.exe that has azure-cli>]
# The Gemini key is read from .env and the access code from %USERPROFILE%\medguard-access-code.txt
# (created if missing). Neither is printed or written to the repository.
param([switch]$NewCode, [string]$Az = 'az', [string]$Rg = 'medguard-rg', [string]$App = 'medguard')
$ErrorActionPreference = 'Stop'
$env:PYTHONWARNINGS = 'ignore'
$repo = Split-Path $PSScriptRoot
$prefix = if ($Az -like '*python.exe') { @('-m', 'azure.cli') } else { @() }
function Invoke-Az { & $Az @prefix @args; if ($LASTEXITCODE -ne 0) { throw "Azure CLI step failed: $($args[0..2] -join ' ')" } }

$line = Get-Content (Join-Path $repo '.env') | Where-Object { $_ -match '^\s*GEMINI_API_KEY\s*=' } | Select-Object -First 1
if (-not $line) { throw 'GEMINI_API_KEY is not in .env' }
$key = ($line -split '=', 2)[1].Trim().Trim('"').Trim("'")
if (-not $key) { throw 'GEMINI_API_KEY in .env is empty' }

$codeFile = Join-Path $env:USERPROFILE 'medguard-access-code.txt'
if ($NewCode -or -not (Test-Path $codeFile)) {
    $chars = 'abcdefghjkmnpqrstuvwxyz23456789'   # 31 symbols, no look-alikes; 16 of them is about 79 bits
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create(); $b = New-Object byte[] 1; $s = ''
    while ($s.Length -lt 16) { $rng.GetBytes($b); if ($b[0] -lt 248) { $s += $chars[$b[0] % 31] } }
    (($s -split '(.{4})' | Where-Object { $_ }) -join '-') | Out-File $codeFile -Encoding ascii
}
$code = (Get-Content -Raw $codeFile).Trim()
if ($code.Length -lt 12) { throw "The access code in $codeFile is too short" }

Write-Host '1/4 storing secrets'
Invoke-Az containerapp secret set -g $Rg -n $App --secrets "gemini-api-key=$key" "access-code=$code" -o none
Write-Host '2/4 connecting them to the app'
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')   # a new revision, so changed secrets take effect
Invoke-Az containerapp update -g $Rg -n $App --set-env-vars 'GEMINI_API_KEY=secretref:gemini-api-key' 'MEDGUARD_ACCESS_CODE=secretref:access-code' "MEDGUARD_CONFIGURED=$stamp" -o none
Write-Host '3/4 opening public HTTPS'
Invoke-Az containerapp ingress enable -g $Rg -n $App --type external --target-port 7860 --transport auto -o none
$fqdn = (Invoke-Az containerapp show -g $Rg -n $App --query properties.configuration.ingress.fqdn -o tsv).Trim()
Write-Host "4/4 testing https://$fqdn"
$env:MEDGUARD_SMOKE_CODE = $code
try { & (Join-Path $repo '.venv\Scripts\python.exe') (Join-Path $repo 'scripts\container_smoke.py') "https://$fqdn" --gemini }
finally { Remove-Item Env:MEDGUARD_SMOKE_CODE }
Write-Host "Access code file: $codeFile"
