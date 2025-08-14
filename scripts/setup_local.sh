#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
VENV=".venv"

$PYTHON -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt

# Ensure local NLTK data (./nltk_data)
export NLTK_DATA="${NLTK_DATA:-./nltk_data}"
python scripts/bootstrap_nltk.py

echo
echo "✅ Local setup complete."
echo "Run the app:"
echo "  export FLASK_DEBUG=1"
echo "  python app.py"
