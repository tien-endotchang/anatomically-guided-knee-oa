#!/usr/bin/env bash
# Local CPU version of command_densenet_drs.txt on the knees in data/OAI/V00:
# all five folds, 2 epochs, OAI only (no local MOST). Same jobs and runs/ layout
# as on Mario, in runs/densenet_drs_local/. Activate your Python environment, then:
#   bash scripts/methods/densenet_drs_local.sh                  # every job in order
# or one job per tmux window, after prepare:
#   bash scripts/methods/densenet_drs_local.sh prepare
#   bash scripts/methods/densenet_drs_local.sh train antonycnn 42       # then its test
#   bash scripts/methods/densenet_drs_local.sh train densenet121 42     # also 21 and 84
# Each train tests its model; the last densenet121 seed also tests the DRS ensemble.
# Reruns skip finished folds and tests. Delete runs/densenet_drs_local to start over.
# SKIP_TESTS=1 skips the unit tests in prepare (Mario always runs them).
set -euo pipefail
# tee hides the terminal from Python: pass its width on so the progress bar stays on one line.
export COLUMNS="${COLUMNS:-$(tput cols 2>/dev/null || echo 80)}"
umask 077
cd "$(dirname "$0")/../.."

h5=$(ls data/OAI/*all_feature*.h5 2>/dev/null | head -n 1)
[[ -n "$h5" ]] || { echo "No *all_feature*.h5 in data/OAI" >&2; exit 1; }
job="$PWD/runs/densenet_drs_local"
export KNEEOA_OAI_H5="$PWD/$h5"
export KNEEOA_RUNS="$job"
export KNEEOA_SPLIT_DIR="$job/splits_qc_v2"
export TORCH_HOME="$job/torch_home"
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
PY=${PY:-python}
images="$PWD/data/OAI/V00"
roi="$job/inputs"
runs="$job/densenet_drs"
local=(--debug --device cpu --workers 0)
mkdir -p "$job/logs"

prepare() {
    [[ ${SKIP_TESTS:-0} == 1 ]] || "$PY" -m unittest tests.test_densenet
    "$PY" -m kneeoa.data.generate_cv_folds --restore
    "$PY" -m kneeoa.methods.densenet_drs.debug --images "$images"
    "$PY" -m kneeoa.methods.densenet_drs.preprocessing prepare oai \
        --images "$images" --points "$images/bonefinder_pts" --out "$roi/oai" --sample
}
train() {   # model seed
    local key=$1; [[ $2 == 42 ]] || key="$1_seed$2"
    "$PY" -m kneeoa.methods.densenet_drs.train --roi "$roi/oai" --model "$1" --seed "$2" \
        --epochs 2 --batch-size 4 --skip-complete --out "$runs/$key/kl/train" "${local[@]}"
    test_single "$1" "$2"   # as on Mario
    if [[ $1 == densenet121 ]] && seeds_complete; then
        (   # parallel seed jobs: only one runs the ensemble
            exec 8>"$job/logs/test-ensemble.lock"
            ! command -v flock >/dev/null || flock -n 8 || exit 0
            test_ensemble densenet121
        )
    fi
}
seeds_complete() {   # all densenet121 seeds have five complete folds
    local s key fold
    for s in 42 21 84; do
        key=densenet121; [[ $s == 42 ]] || key="densenet121_seed$s"
        for fold in 1 2 3 4 5; do
            [[ -f "$runs/$key/kl/train/fold$fold/complete.json" ]] || return 1
        done
    done
}
test_single() {   # model seed
    "$PY" -m kneeoa.methods.densenet_drs.inference_k_fold --dataset oai --roi-root "$roi" \
        --runs "$runs" --skip-complete --model "$1" --seed "$2" "${local[@]}"
}
test_ensemble() {   # model
    "$PY" -m kneeoa.methods.densenet_drs.inference_k_fold --dataset oai --roi-root "$roi" \
        --runs "$runs" --skip-complete --model "$1" --mode ensemble --seeds 42 21 84 "${local[@]}"
}
run() {   # job arguments; one log per job, named as on Mario
    local name=$1
    [[ $# == 1 ]] || name="$1-$2"
    [[ $# != 3 ]] || name="$name-seed$3"
    case "$1" in
        prepare|train) fn=$1 ;;
        test) fn=test_single ;;
        test-ensemble) fn=test_ensemble ;;
        *) sed -n '2,12p' "$0" >&2; exit 2 ;;
    esac
    shift
    echo "== $name"
    "$fn" "$@" 2>&1 | tee -a "$job/logs/$name.log"
}

if [[ $# -gt 0 ]]; then
    run "$@"
else
    run prepare
    run train antonycnn 42
    for seed in 42 21 84; do run train densenet121 "$seed"; done   # seed 84 also tests the ensemble
fi
echo "Done. Open $job"
