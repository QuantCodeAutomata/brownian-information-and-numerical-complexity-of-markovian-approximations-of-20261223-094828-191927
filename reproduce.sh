#!/usr/bin/env bash
# Runs the tests and all experiments. Pass --full for the larger configuration.
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
for i in 1 2 3 4 5 6 7 8; do
    python -m "exp.exp${i}" "$@"
done
