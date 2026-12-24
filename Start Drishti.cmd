@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Drishti needs its Python environment. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m desktop --speak
if errorlevel 1 pause
