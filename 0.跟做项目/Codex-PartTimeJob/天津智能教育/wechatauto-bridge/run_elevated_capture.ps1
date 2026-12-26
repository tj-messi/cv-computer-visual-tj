$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $here
$env:PYTHONUTF8 = '1'
$state = Join-Path $here 'state'
$captures = Join-Path $here 'captures'
New-Item -ItemType Directory -Path $state -Force | Out-Null
New-Item -ItemType Directory -Path $captures -Force | Out-Null
& (Join-Path $here '.venv\Scripts\python.exe') (Join-Path $here 'wechatauto_bridge.py') --config (Join-Path $here 'config.json') capture --out (Join-Path $captures 'two-groups.json') --limit 100 --force *> (Join-Path $state 'capture-two-groups.log')
exit $LASTEXITCODE
