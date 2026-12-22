#!/usr/bin/env bash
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

BIN="$DIR/target/release/aurasense-studio"
if [ ! -x "$BIN" ]; then
  echo "Building AuraSense Studio release binary..."
  (cd "$DIR" && cargo build --release)
fi

exec "$BIN" "$@"
