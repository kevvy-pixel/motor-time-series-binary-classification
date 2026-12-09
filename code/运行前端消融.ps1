param([string]$Python)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$Python) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONNOUSERSITE = '1'
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
& $Python (Join-Path $PSScriptRoot 'run_frontend_ablation.py') 2>&1 |
    Tee-Object -FilePath (Join-Path $root "logs\frontend_ablation_$stamp.log")
exit $LASTEXITCODE

