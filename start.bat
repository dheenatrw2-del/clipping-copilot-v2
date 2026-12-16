@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

set "PY_EXE=%LocalAppData%\Programs\Python\Python315\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

start "" cmd /c "timeout /t 2 /nobreak >nul && start "" "http://127.0.0.1:8787""
"%PY_EXE%" src\main.py
pause
