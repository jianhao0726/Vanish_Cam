@echo off
setlocal
cd /d "%~dp0"

echo [VanishCam Web] Starting local server at http://localhost:8000 ...
echo [VanishCam Web] Press Ctrl+C in this window to stop.
start "" "http://localhost:8000"
python -m http.server 8000
pause
