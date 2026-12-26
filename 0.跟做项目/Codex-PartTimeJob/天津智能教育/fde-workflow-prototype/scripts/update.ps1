param(
    [string]$Branch = "JunzeZhu",
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($DataDir)) {
    $DataDir = Join-Path $AppDir "client_data"
}
$DbFile = Join-Path (Join-Path $DataDir "db") "physflow.db"
$BackupDir = Join-Path $DataDir "backups"
New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

# 1. 更新前自动备份客户数据库（零覆盖保障）
if (Test-Path $DbFile) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $bakPath = Join-Path $BackupDir "physflow_$stamp.db"
    Copy-Item $DbFile $bakPath -Force
    Write-Host "[1/4] 已备份数据库至: $bakPath" -ForegroundColor Cyan
} else {
    Write-Host "[1/4] 暂未检测到现有数据库，跳过备份。" -ForegroundColor DarkGray
}

# 2. 停止后台服务
Write-Host "[2/4] 正在停止后台服务..." -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "stop_background.ps1") -DataDir $DataDir

# 3. 仅拉取 app 代码（client_data/ 已被 .gitignore 隔离）
Write-Host "[3/4] 正在拉取最新流程代码 ($Branch)..." -ForegroundColor Cyan
Set-Location $AppDir
git pull origin $Branch

# 4. 重新后台挂起
Write-Host "[4/4] 正在重新拉起服务..." -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "start_background.ps1") -DataDir $DataDir
