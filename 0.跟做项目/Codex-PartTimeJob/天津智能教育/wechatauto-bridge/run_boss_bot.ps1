$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $here '.venv\Scripts\python.exe'
$script = Join-Path $here 'boss_bot.py'
Start-Process -FilePath $python -ArgumentList @('-u', $script) -WorkingDirectory $here -Verb RunAs
