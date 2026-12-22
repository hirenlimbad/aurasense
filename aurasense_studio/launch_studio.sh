#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR/.."

BIN="$DIR/target/release/aurasense-studio"
if [ ! -x "$BIN" ]; then
  echo "Building AuraSense Studio release binary..."
  (cd "$DIR" && cargo build --release)
fi

exec "$BIN" "$@"
