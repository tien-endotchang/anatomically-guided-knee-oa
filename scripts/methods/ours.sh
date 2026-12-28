#!/usr/bin/env bash
set -euo pipefail
usage() { echo 'Usage: bash scripts/methods/ours.sh {train|test-oai|test-most|all} [kl|kl_oarsi]' >&2; exit 2; }
[[ $# -ge 1 && $# -le 2 ]] || usage
case "$1" in train|test-oai|test-most|all) action=$1 ;; *) usage ;; esac
tasks=(kl kl_oarsi)
if [[ $# == 2 ]]; then
    case "$2" in kl|kl_oarsi) tasks=("$2") ;; *) usage ;; esac
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python}"
device="${DEVICE:-cuda}"
epochs=200
train_args=(--skip-complete)
if [[ -n ${KNEEOA_SMOKE_DIR:-} ]]; then
    smoke=$KNEEOA_SMOKE_DIR
    [[ $action == all && $smoke == /* && -f "$smoke/most_fixture.h5" ]] || exit 2
    export KNEEOA_RUNS="$smoke"
    export KNEEOA_OAI_H5="$smoke/V00_knee_patches_patient_grouped_16_100_all_feature.h5"
    export KNEEOA_MOST_H5="$smoke/most_fixture.h5"
    device=cpu
    epochs=5
    train_args+=(--smoke-dir "$smoke" --h5 "$KNEEOA_OAI_H5")
else
    "$PY" -m kneeoa.data.generate_cv_folds --restore
    if [[ $action != test-most ]]; then
        "$PY" -m kneeoa.check_oai --task "${tasks[${#tasks[@]}-1]}"
    fi
fi
"$PY" -m kneeoa.environment "$device" "$action" "${tasks[@]}"
if [[ $action == all || $action == test-most ]]; then
    "$PY" -c 'from kneeoa.methods.ours.config import MOST_H5_FILE; from kneeoa.methods.ours.inference_k_fold import most_ids; most_ids(MOST_H5_FILE, check_patches=True)'
fi
for task in "${tasks[@]}"; do
    train=("${train_args[@]}")
    if [[ -n ${KNEEOA_SMOKE_DIR:-} ]]; then train+=(--out "$smoke/ours/$task/train"); fi
    if [[ $action == all || $action == train ]]; then
        "$PY" -m kneeoa.methods.ours.train_k_fold --task "$task" --num_epochs "$epochs" "${train[@]}" --device "$device"
    fi
    for dataset in oai most; do
        if [[ $action == all || $action == test-"$dataset" ]]; then
            predict=(--task "$task" --dataset "$dataset" --device "$device")
            if [[ $action == all ]]; then predict+=(--skip-complete); fi
            if [[ -n ${KNEEOA_SMOKE_DIR:-} ]]; then
                h5=$KNEEOA_OAI_H5
                if [[ $dataset == most ]]; then h5=$KNEEOA_MOST_H5; fi
                predict+=(--smoke-dir "$smoke" --h5 "$h5" --models "$smoke/ours/$task/train" --out "$smoke/ours/$task/$dataset")
            fi
            "$PY" -m kneeoa.methods.ours.inference_k_fold "${predict[@]}"
        fi
    done
done
