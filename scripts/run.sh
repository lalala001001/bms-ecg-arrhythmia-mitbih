#!/usr/bin/env bash
# Convenience launcher for Linux / macOS.
#   ./scripts/run.sh all
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m bms_ecg "$@"
