#!/usr/bin/env bash
set -euo pipefail
python /app/scripts/ensure_nltk.py
exec "$@"
