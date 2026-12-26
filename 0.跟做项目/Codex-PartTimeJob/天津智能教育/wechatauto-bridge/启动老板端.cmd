@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Runtime not found. Run setup_boss.ps1 first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" boss_console.py
pause
