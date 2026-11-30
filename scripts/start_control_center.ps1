# Start the QORGAU AI control center on Windows (PowerShell 7+).
# Usage:  ./scripts/start_control_center.ps1
#         $env:QORGAU_ADMIN_PASSWORD = "choose-a-long-password"; ./scripts/start_control_center.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Creating virtual environment..."
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $python -c "from qorgau.api.app import create_app; import uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install --quiet --disable-pip-version-check -e ".[api]"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not $env:QORGAU_ADMIN_PASSWORD -and -not (Test-Path "artifacts/control_center/control_center.sqlite3")) {
    Write-Host "No admin password set. A random one will be generated and printed once."
}

if (-not (Test-Path "frontend/dist/index.html")) {
    Write-Host "Frontend bundle missing. Build it with: cd frontend; npm install; npm run build"
    Write-Host "(The API still works without the UI at /api/v1/health.)"
}

& $python -m qorgau serve --host 127.0.0.1 --port 8080
exit $LASTEXITCODE
