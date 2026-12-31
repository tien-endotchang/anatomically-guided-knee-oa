#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
source "$repo/scripts/methods/baseline.sh"
# See docs/baselines.md for private input paths and the method environment.
py="${PY:-$(command -v python3)}"
export PYTHONPATH="$repo/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JOB="${JOB:-$repo/runs/tiulpin2018_scheme_c}"
export KNEEOA_OAI_H5="${KNEEOA_OAI_H5:-$HOME/kneeoa-data/oai.h5}"
export KNEEOA_MOST_H5="${KNEEOA_MOST_H5:-$HOME/kneeoa-data/most.h5}"
export OAI_ROOT="${OAI_ROOT:-$HOME/kneeoa-data/oai}"
export MOST_ROOT="${MOST_ROOT:-$HOME/kneeoa-data/most}"
export KNEEOA_SPLIT_DIR="$JOB/splits_qc_v2" KNEEOA_RUNS="$JOB/runs"
export WORKERS="${WORKERS:-2}"
if ! "$py" -V; then echo "Set PY to the active method environment's Python path" >&2; exit 1; fi
if [[ "${1:-}" != local ]]; then
    baseline_clean_checkout "$repo"
fi
check() { "$py" -B -u "$here/check.py" "$1"; }
mkdir -p "$JOB"
if command -v flock >/dev/null; then
    exec 9>"$JOB/.lock"
    flock -n 9 || { echo 'Job already running'; exit 1; }
fi
# Record the checkout once. Never relabel existing outputs after a pull.
revision="$(git -C "$repo" rev-parse HEAD)"
if [[ -f "$JOB/REVISION" ]]; then
    if [[ "$(cat "$JOB/REVISION")" != "$revision" ]]; then
        echo "Different job revision. Resume from the original commit or set a fresh JOB." >&2
        exit 1
    fi
elif [[ -e "$KNEEOA_RUNS/scheme_c" ]]; then
    echo "Unversioned study found. Set a fresh JOB." >&2
    exit 1
else
    printf '%s\n' "$revision" > "$JOB/REVISION"
fi
export KNEEOA_REVISION="$revision"
case "${1:-}" in
    all|study)
        if [[ ! -e "$KNEEOA_RUNS/scheme_c/results" ]]; then baseline_check_gpu "$py"; fi ;;
    gpu) baseline_check_gpu "$py" ;;
esac
echo "Tiulpin 2018 $revision | $JOB"
verify() { "$py" -B "$here/verify.py" "$1"; }
study() {
    if [[ ! -e "$KNEEOA_RUNS/scheme_c/results" ]]; then
        echo "[5/6] Checking reports, training and evaluating 5 folds x 3 seeds"
        verify ready
        "$py" -B -u -m kneeoa.methods.tiulpin2018.scheme_c --inputs "$JOB/inputs" --device cuda --workers "$WORKERS"
    fi
    echo "[6/6] Verifying predictions, Grad-CAM and metrics"
    verify scores
    echo "Completed. See $JOB/study_summary.json"
}
case "${1:-}" in
    all)
        if [[ ! -e "$KNEEOA_RUNS/scheme_c/results" ]]; then
            echo "[1/6] Checking dependencies, CUDA and data paths"
            check preflight
            echo "[2/6] Preparing and verifying OAI"
            check oai
            echo "[3/6] Preparing and verifying MOST"
            check most
            echo "[4/6] CUDA smoke test"
            check gpu
        fi
        study ;;
    prepare) check oai; check most ;;
    oai|most|gpu|local) check "$1" ;;
    study) study ;;
    scores) verify scores ;;
    *) echo 'Usage: bash run.sh {all|prepare|oai|most|gpu|local|study|scores}' >&2; exit 2 ;;
esac
