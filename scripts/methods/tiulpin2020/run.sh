#!/usr/bin/env bash
set -euo pipefail
umask 077
case "${1:-}" in
    all|prepare|gpu|study|local|verify) ;;
    *) echo "Expected local, prepare, gpu, study, all or verify"; exit 2 ;;
esac
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
# See docs/baselines.md for private input paths and the method environment.
py="${PY:-$(command -v python3)}"
export JOB="${JOB:-$repo/runs/tiulpin2020_scheme_c}"
export WEIGHTS="${WEIGHTS:-$JOB/weights}"
export KNEEOA_OAI_H5="${KNEEOA_OAI_H5:-$HOME/kneeoa-data/oai.h5}"
export KNEEOA_MOST_H5="${KNEEOA_MOST_H5:-$HOME/kneeoa-data/most.h5}"
export OAI_ROOT="${OAI_ROOT:-$HOME/kneeoa-data/oai}"
export MOST_ROOT="${MOST_ROOT:-$HOME/kneeoa-data/most}"
export KNEEOA_SPLIT_DIR="$JOB/splits_qc_v2"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$JOB"
if command -v flock >/dev/null; then
    exec 9>"$JOB/.lock"
    flock -n 9 || { echo "Another run is active"; exit 1; }
fi
revision="$(git -C "$repo" rev-parse HEAD)"
if [[ "${1:-}" != local ]]; then
    [[ -z "$(git -C "$repo" status --porcelain --untracked-files=normal)" ]] || { echo 'Use a clean checkout'; exit 1; }
    if [[ -e "$JOB/REVISION" ]]; then
        [[ "$(cat "$JOB/REVISION")" == "$revision" ]] || { echo 'Revision changed. Use a fresh JOB.'; exit 1; }
    else
        printf '%s\n' "$revision" >"$JOB/REVISION"
    fi
else
    revision="$revision-local"
fi
export KNEEOA_REVISION="$revision"
if [[ "${TIULPIN2020_MARIO:-0}" == 1 ]]; then
    "$py" -B -u "$repo/scripts/methods/tiulpin2020/mario.py" "$1"
fi
if [[ "$1" == verify ]]; then
    exec "$py" -B -m kneeoa.methods.tiulpin2020.verify
fi
if [[ "$1" != local && -e "$JOB/study_summary.json" ]]; then
    echo "Study already complete. Use verify or a fresh JOB."
    exit 1
fi
echo "Tiulpin 2020 $revision $JOB"
"$py" -B -u -m kneeoa.methods.tiulpin2020.study "${1:?Specify local, prepare, gpu, study or all}"
if [[ "$1" == all || "$1" == study ]]; then
    "$py" -B -m kneeoa.methods.tiulpin2020.verify
fi
