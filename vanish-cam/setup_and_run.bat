@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [VanishCam] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [VanishCam] Failed to create virtual environment. Make sure Python 3.10+ is installed and on PATH.
        pause
        exit /b 1
    )
)

echo [VanishCam] Installing / checking dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [VanishCam] Dependency installation failed.
    pause
    exit /b 1
)

echo [VanishCam] Launching VanishCam...
".venv\Scripts\python.exe" main.py %*
pause
