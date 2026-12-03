$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

& (Join-Path $PSScriptRoot "start_db.ps1")

Set-Location $projectRoot
$env:PYTHONPYCACHEPREFIX = Join-Path $projectRoot ".cache\pycache"

& ".\.venv\Scripts\python.exe" -m pytest -q
exit $LASTEXITCODE