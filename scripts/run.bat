@echo off
title HackRF UAS Sentinel
cd /d "%~dp0\.."

if not exist .venv\Scripts\python.exe (
    echo Virtual environment not found. Run scripts\install.bat first.
    pause
    exit /b 1
)

echo Starting HackRF UAS Sentinel Web Dashboard on http://127.0.0.1:8080 ...
start "" http://127.0.0.1:8080
.venv\Scripts\python.exe -m sentinel %*
pause
