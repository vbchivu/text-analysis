#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
export NLTK_DATA="${NLTK_DATA:-./nltk_data}"
export PORT="${PORT:-5000}"
python app.py
