#!/usr/bin/env bash
# Startup script for AuraSense Web Studio

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR/.."

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
if [ "${AURASENSE_SKIP_DOWNLOAD:-0}" != "1" ] && [ -n "$PYTHON" ] && [ -f "download_weights.py" ]; then
  if ! "$PYTHON" download_weights.py --check >/dev/null 2>&1; then
    echo "Pretrained weights missing — downloading from Hugging Face..."
    "$PYTHON" download_weights.py
  fi
fi

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"

echo "================================================================="
echo "   Starting AuraSense Decoupled Olfactory Intelligence Studio    "
echo "   URL: http://${HOST}:${PORT}                                   "
echo "================================================================="

exec "$PYTHON" web_app/server.py
