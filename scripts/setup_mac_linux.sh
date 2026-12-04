#!/usr/bin/env bash
set -euo pipefail

# Prefer Python 3.12 (pre-built geospatial wheels on macOS/Linux)
if command -v python3.12 >/dev/null 2>&1; then
    PY=python3.12
elif command -v python3.11 >/dev/null 2>&1; then
    PY=python3.11
else
    PY=python3
fi

echo "Using $PY ($($PY --version))"
$PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete! Next steps:"
echo "  1. source .venv/bin/activate"
echo "  2. earthengine authenticate"
echo "  3. streamlit run dashboard.py"
