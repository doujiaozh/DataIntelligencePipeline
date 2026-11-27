$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot 'build.ps1')
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Set-Location $root
& (Join-Path $root 'build\pipeline\bridge.exe')
exit $LASTEXITCODE
