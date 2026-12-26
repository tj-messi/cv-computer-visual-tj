param(
    [string]$DataDir = ""
)

$AppDir = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($DataDir)) {
    $DataDir = Join-Path $AppDir "client_data"
}
$PidFile = Join-Path $DataDir "run.pid"

if (-not (Test-Path $PidFile)) {
    Write-Host "未找到 run.pid，服务可能未处于后台运行状态。" -ForegroundColor Yellow
    exit 0
}

$targetPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
if ($targetPid -and (Get-Process -Id $targetPid -ErrorAction SilentlyContinue)) {
    Stop-Process -Id $targetPid -Force
    Write-Host "已停止 PhysFlow 后台服务 (PID=$targetPid)" -ForegroundColor Green
} else {
    Write-Host "PID=$targetPid 进程已不存在。" -ForegroundColor Yellow
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
