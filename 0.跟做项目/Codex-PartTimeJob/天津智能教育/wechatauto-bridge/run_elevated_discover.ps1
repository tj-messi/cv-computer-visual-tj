$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $here
$env:PYTHONUTF8 = '1'
$state = Join-Path $here 'state'
New-Item -ItemType Directory -Path $state -Force | Out-Null
& (Join-Path $here '.venv\Scripts\python.exe') (Join-Path $here 'discover_live.py') --out (Join-Path $state 'discovery.json') *> (Join-Path $state 'discover.log')
exit $LASTEXITCODE
