#!/usr/bin/env bash
# P0 and Scheme C, positive HiResCAM. Everything under --out is private.
set -euo pipefail
umask 077
base="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$base/src"
export MPLBACKEND=Agg
exec python3 -B -m kneeoa.explainability "$@"
