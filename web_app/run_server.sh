#!/usr/bin/env bash
# Startup script for AuraSense Web Studio

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR/.."

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"

echo "================================================================="
echo "   Starting AuraSense Decoupled Olfactory Intelligence Studio    "
echo "   URL: http://${HOST}:${PORT}                                   "
echo "================================================================="

exec "$PYTHON" web_app/server.py
