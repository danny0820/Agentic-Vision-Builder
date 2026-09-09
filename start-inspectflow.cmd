@echo off
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
  echo Please install dependencies first. See README.md.
  pause
  exit /b 1
)
".venv312\Scripts\python.exe" scripts\launch.py
pause
