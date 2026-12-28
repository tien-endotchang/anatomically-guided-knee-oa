#!/usr/bin/env bash
# Keep statistics, private figures and author TeX separate.
set -euo pipefail
umask 077
base="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$base/src"
export MPLBACKEND=Agg
exec python3 -B -m kneeoa.publication "$@"
