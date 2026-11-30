# QORGAU AI - Windows 11 setup
#
#   powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Models
#
# Creates a Python 3.11 virtual environment, installs the package in editable
# mode with development tools, optionally downloads the verified model weights,
# and finishes with the environment audit (python -m qorgau doctor).

param(
    [switch]$Models,
    [switch]$SkipInstall,
    [string]$Python = "py -3.11"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
Set-Location $repoRoot

Write-Host "==> repository: $repoRoot"

$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "==> creating .venv with $Python"
    if ($Python -like "py *") {
        $parts = $Python.Split(" ")
        & $parts[0] $parts[1] -m venv .venv
    } else {
        & $Python -m venv .venv
    }
} else {
    Write-Host "==> reusing existing .venv"
}

if (-not $SkipInstall) {
    Write-Host "==> installing dependencies (editable install + dev tools)"
    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -e ".[dev]"
}

if ($Models) {
    Write-Host "==> downloading verified model weights"
    & $venvPython scripts\download_models.py --model yolox_nano
}

Write-Host "==> environment audit"
& $venvPython scripts\doctor.py

Write-Host ""
Write-Host "Done. Activate the environment with:"
Write-Host "    .\.venv\Scripts\Activate.ps1"
Write-Host "Then run:"
Write-Host "    python -m qorgau --help"
