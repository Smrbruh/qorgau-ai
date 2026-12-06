param(
    [string]$PrivateRoot = (Join-Path $env:LOCALAPPDATA 'QORGAU/private/D1-c10621f'),
    [string]$Output = (Join-Path $PrivateRoot 'engineering-v3')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
& "$repo/.venv/Scripts/python.exe" -m qorgau.research.engineering stage `
    --root "$PrivateRoot/data" --rights "$PrivateRoot/uvh-rights.json" `
    --checkpoint "$repo/artifacts/p51/yolox_nano.pth" --output $Output `
    --recipe "$repo/research/v3.1/configs/E1.json"
exit $LASTEXITCODE
