#!/usr/bin/env bash
# Serve the NeuroHazard demo on localhost. No build step, no dependencies.
PORT="${1:-8000}"
cd "$(dirname "$0")/web" || exit 1
echo "NeuroHazard demo  ->  http://localhost:${PORT}"
echo "Ctrl-C to stop."
python3 -m http.server "$PORT"
