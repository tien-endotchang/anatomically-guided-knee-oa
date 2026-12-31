#!/usr/bin/env bash
# Historical report only. For the current paper see docs/publication.md.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
exec "${PY:-python}" -m kneeoa.reporting.manuscript "$@"
