#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src"
exec python3 -B -m kneeoa.methods.ours.p0_ensemble "$@"
