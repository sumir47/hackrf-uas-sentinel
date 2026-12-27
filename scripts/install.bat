@echo off
title HackRF UAS Sentinel - Windows Setup
echo ============================================================
echo   HACKRF UAS SENTINEL - WINDOWS INSTALLER
echo ============================================================
echo.

cd /d "%~dp0\.."

python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python 3.10+ not found in PATH.
    echo Download from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist .venv (
    echo [1/3] Creating virtual environment (.venv)...
    python -m venv .venv
) else (
    echo [1/3] Virtual environment (.venv) already exists.
)

echo [2/3] Installing Python dependencies...
call .venv\Scripts\python.exe -m pip install --upgrade pip -q
call .venv\Scripts\pip.exe install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo [3/3] Checking HackRF driver/tools...
hackrf_info >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [NOTE] hackrf_info not found in PATH.
    echo        Install Radioconda (https://github.com/ryanvolz/radioconda) and add
    echo        C:\Users\YOUR_USER\radioconda\Library\bin to your System PATH
    echo        so both hackrf.dll (native streaming) and hackrf_info work.
    echo        You can still test immediately in RF Simulator mode via: scripts\run.bat --simulate
) else (
    echo        HackRF tools detected!
)

echo.
echo Setup complete! Launch with: scripts\run.bat
pause
