#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
exec "${PY:-python}" -m kneeoa.reporting.manuscript "$@"
