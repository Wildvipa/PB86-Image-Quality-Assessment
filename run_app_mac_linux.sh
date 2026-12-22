#!/usr/bin/env bash
# PB86 Medical Image Quality Assessment Launcher for macOS and Linux
cd "$(dirname "$0")"

echo "====================================================================="
echo "   PB86 AI Medical Image Technical Quality Assessment System"
echo "====================================================================="
echo ""

if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 could not be found. Please install Python 3.9+."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[STEP 1/3] Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

echo "[STEP 2/3] Installing dependencies..."
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt

echo ""
echo "[STEP 3/3] Starting Streamlit Application at http://localhost:8501 ..."
echo "====================================================================="
python3 -m streamlit run app.py
