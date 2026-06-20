$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
$MatplotlibCache = Join-Path $ProjectRoot ".matplotlib-cache"
$KaggleConfig = Join-Path $ProjectRoot ".kaggle"

if (-not (Test-Path $VenvActivate)) {
    Write-Error "Virtual environment not found. Run: python -m venv .venv"
    exit 1
}

New-Item -ItemType Directory -Force -Path $MatplotlibCache | Out-Null
New-Item -ItemType Directory -Force -Path $KaggleConfig | Out-Null

$env:MPLCONFIGDIR = $MatplotlibCache
$env:KAGGLE_CONFIG_DIR = $KaggleConfig
if (-not $env:LOKY_MAX_CPU_COUNT) {
    $env:LOKY_MAX_CPU_COUNT = [Math]::Max(1, [Environment]::ProcessorCount - 1)
}

& $VenvActivate

Write-Host "Credit risk environment activated."
Write-Host "MPLCONFIGDIR=$env:MPLCONFIGDIR"
Write-Host "KAGGLE_CONFIG_DIR=$env:KAGGLE_CONFIG_DIR"
Write-Host "LOKY_MAX_CPU_COUNT=$env:LOKY_MAX_CPU_COUNT"
