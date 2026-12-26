param(
    [int]$Port = 8765,
    [string]$HostAddr = "127.0.0.1",
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($DataDir)) {
    throw "Specify an isolated -DataDir. For Stage 1 use python scripts/replay.py"
}

$DbDir = Join-Path $DataDir "db"
$LogDir = Join-Path $DataDir "logs"
$PidFile = Join-Path $DataDir "run.pid"
New-Item -ItemType Directory -Path $DbDir, $LogDir -Force | Out-Null

if (Test-Path $PidFile) {
    $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Host "PhysFlow 已在后台运行中 (PID=$oldPid)。如需重启请先运行 scripts\stop_background.ps1" -ForegroundColor Yellow
        exit 0
    }
}

$env:PHYSFLOW_DATA_DIR = $DbDir
$OutLog = Join-Path $LogDir "server.out.log"
$ErrLog = Join-Path $LogDir "server.err.log"

$proc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", $HostAddr, "--port", "$Port" `
    -WorkingDirectory $AppDir `
    -WindowStyle Hidden `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -PassThru

Set-Content -Path $PidFile -Value $proc.Id -Encoding UTF8
Start-Sleep -Seconds 2

Write-Host "PhysFlow 已在后台挂起运行!" -ForegroundColor Green
Write-Host "  PID       : $($proc.Id)"
Write-Host "  工作台地址 : http://127.0.0.1:$Port/index.html"
Write-Host "  数据目录   : $DbDir"
Write-Host "  日志路径   : $LogDir"
Write-Host "  停止命令   : powershell -ExecutionPolicy Bypass -File scripts\stop_background.ps1"
