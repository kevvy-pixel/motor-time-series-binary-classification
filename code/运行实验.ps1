param(
    [string]$Python,
    [int]$Batch = 32,
    [int]$Epochs = 25,
    [switch]$Benchmark
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (!$Python) {
    $Python = (Get-Command python -ErrorAction Stop).Source
}
$env:PYTHONNOUSERSITE = '1'
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null
$env:PYTHONUNBUFFERED = '1'
$flags = @('--batch', "$Batch", '--epochs', "$Epochs")
if ($Benchmark) { $flags += '--benchmark' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = Join-Path $root "logs\experiment_$stamp.log"
& $Python (Join-Path $PSScriptRoot 'run_experiment.py') @flags 2>&1 | Tee-Object -FilePath $log
exit $LASTEXITCODE

