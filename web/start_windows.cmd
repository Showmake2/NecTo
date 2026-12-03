@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Create the .venv environment first; see README.zh-CN.md.
  exit /b 1
)
".venv\Scripts\python.exe" "web\NecTo_web.py" --device cpu %*
