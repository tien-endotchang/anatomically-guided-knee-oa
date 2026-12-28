#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    prepare|verify|inventory) module=preprocessing ;;
    scheme-c) module=scheme_c; shift ;;
    gradcam) module=gradcam; shift ;;
    *) module=experiment ;;
esac
exec "${PY:-python}" -B -m "kneeoa.methods.tiulpin2018.$module" "$@"
