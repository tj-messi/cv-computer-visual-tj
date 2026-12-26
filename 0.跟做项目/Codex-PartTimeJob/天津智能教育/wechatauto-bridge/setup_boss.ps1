$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $here
$env:PYTHONUTF8 = '1'

$basePython = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $basePython) { throw 'Python not found. Install 64-bit Python 3.10+ (3.12 recommended).' }
Write-Host "Python: $basePython"

if (-not (Test-Path -LiteralPath (Join-Path $here '.venv\Scripts\python.exe'))) {
    & $basePython -m venv (Join-Path $here '.venv')
}
$venvPy = Join-Path $here '.venv\Scripts\python.exe'
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r (Join-Path $here 'requirements-boss.txt')

$vendor = Join-Path (Split-Path -Parent $here) 'wechatauto-replica'
if (-not (Test-Path -LiteralPath (Join-Path $vendor 'pyproject.toml'))) {
    throw "wechatauto-replica not found: $vendor (keep it next to wechatauto-bridge)"
}
& $venvPy -m pip install -e $vendor

if (-not (Test-Path -LiteralPath (Join-Path $here '.env'))) {
    Copy-Item -LiteralPath (Join-Path $here '.env.example') -Destination (Join-Path $here '.env')
    Write-Host 'Created .env. Fill in PomoAI key via the Daily Report UI Model Config, or edit .env.'
}

# The semantic service needs torch/transformers in the base interpreter. If the
# machine lacks them, create an isolated semantic venv and point the bridge to it.
& $basePython -c "import torch, transformers" 2>$null
if ($LASTEXITCODE -ne 0) {
    $semanticVenv = Join-Path $here '.semantic-venv'
    if (-not (Test-Path -LiteralPath (Join-Path $semanticVenv 'Scripts\python.exe'))) {
        & $basePython -m venv $semanticVenv
    }
    $semPy = Join-Path $semanticVenv 'Scripts\python.exe'
    & $semPy -m pip install torch transformers
    $envFile = Join-Path $here '.env'
    Add-Content -LiteralPath $envFile -Value "PHYSFLOW_SEMANTIC_PYTHON=$semPy"
}

Write-Host ''
Write-Host 'Setup complete. Double-click the Start cmd file to launch live monitor + daily report UI.'
Write-Host 'The report UI opens at http://127.0.0.1:8766/ (password is printed in the console).'
