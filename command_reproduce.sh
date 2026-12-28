#!/usr/bin/env bash
# Run from the repository root with a private job file.
set -euo pipefail
umask 077
base="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$base/src" MPLBACKEND=Agg
exec python3 -B -m kneeoa.reproduction "$@"
