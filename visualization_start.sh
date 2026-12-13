#!/usr/bin/env bash
# Start the live 3D viewer (opens http://127.0.0.1:8000). Extra args are passed through,
# e.g. ./visualization_start.sh --layout cramped_room --seed 3
# Runs from the repo root with the shared virtualenv there (.venv).
cd "$(dirname "$0")" && exec .venv/bin/python -m visualization.live "$@"
