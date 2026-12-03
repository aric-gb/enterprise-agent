$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pgBin = Join-Path $projectRoot ".runtime\postgresql\pgsql\bin"
$pgData = Join-Path $projectRoot ".runtime\pgdata"
$pgLog = Join-Path $projectRoot ".runtime\postgresql.log"

$pgCtl = Join-Path $pgBin "pg_ctl.exe"
$pgIsReady = Join-Path $pgBin "pg_isready.exe"

if (-not (Test-Path -LiteralPath $pgCtl)) {
    throw "pg_ctl.exe not found: $pgCtl"
}

if (-not (Test-Path -LiteralPath $pgData)) {
    throw "PostgreSQL data directory not found: $pgData"
}

& $pgIsReady -h 127.0.0.1 -p 5432 *> $null

if ($LASTEXITCODE -eq 0) {
    Write-Host "PostgreSQL is already running."
    exit 0
}

Write-Host "Starting PostgreSQL..."

& $pgCtl `
    -D $pgData `
    -l $pgLog `
    -o "-p 5432" `
    start

if ($LASTEXITCODE -ne 0) {
    throw "Failed to start PostgreSQL. Check log: $pgLog"
}

for ($attempt = 1; $attempt -le 20; $attempt++) {
    Start-Sleep -Milliseconds 500

    & $pgIsReady -h 127.0.0.1 -p 5432 2>&1 | Out-Null

    if ($LASTEXITCODE -eq 0) {
        Write-Host "PostgreSQL is ready at 127.0.0.1:5432"
        exit 0docker version
docker compose version
    }
}

throw "PostgreSQL did not become ready. Check log: $pgLog"