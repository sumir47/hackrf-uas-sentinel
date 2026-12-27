#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "============================================================"
echo "  HACKRF UAS SENTINEL - LINUX / MACOS SETUP"
echo "============================================================"

if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 (3.10+) not found."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    python3 -m venv .venv
else
    echo "[1/3] Virtual environment (.venv) already exists."
fi

echo "[2/3] Installing Python dependencies..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt

echo "[3/3] Checking HackRF library/tools..."
if command -v hackrf_info >/dev/null 2>&1; then
    echo "      HackRF tools found."
else
    echo "[NOTE] HackRF tools not found. On Debian/Ubuntu/Raspberry Pi run:"
    echo "       sudo apt update && sudo apt install -y hackrf libhackrf0 libhackrf-dev"
    echo "       You can still test immediately in simulator mode: ./scripts/run.sh --simulate"
fi

echo ""
echo "Setup complete! Launch with: ./scripts/run.sh"
