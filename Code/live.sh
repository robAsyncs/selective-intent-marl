#!/usr/bin/env bash
# Start the CACL live viewer (opens http://127.0.0.1:8000). Extra args are passed through,
# e.g. ./live.sh --layout cramped_room --seed 3
cd "$(dirname "$0")" && exec uv run python -m cacl.live "$@"
