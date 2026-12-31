#!/usr/bin/env bash
# One job per call, so train and test jobs can run in parallel (one GPU each):
#   bash scripts/methods/densenet_drs.sh prepare                    # run once, first
#   bash scripts/methods/densenet_drs.sh train antonycnn 42
#   bash scripts/methods/densenet_drs.sh train densenet121 42       # also 21 and 84
#   bash scripts/methods/densenet_drs.sh test antonycnn 42
#   bash scripts/methods/densenet_drs.sh test densenet121 42
#   bash scripts/methods/densenet_drs.sh test-ensemble densenet121  # seeds 42 21 84
set -euo pipefail
usage() { echo 'Usage: bash scripts/methods/densenet_drs.sh {prepare | train MODEL SEED | test MODEL SEED | test-ensemble MODEL}  (DEBUG=1: local sample cache, all folds)' >&2; exit 2; }
[[ $# -ge 1 ]] || usage
action=$1
case "$action" in
    prepare) [[ $# == 1 ]] || usage ;;
    train|test) [[ $# == 3 ]] || usage; model=$2; seed=$3 ;;
    test-ensemble) [[ $# == 2 ]] || usage; model=$2 ;;
    *) usage ;;
esac
ensemble_seeds=(42 21 84)   # DRS ensemble: same-fold models, logits summed
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python}"
device="${DEVICE:-cuda}"
roi="${ROI_DIR:-$root/runs/densenet_drs/inputs}"
oai_images="${OAI_IMAGES:-${OAI_ROOT:-$HOME/kneeoa-data/oai}/V00}"
oai_points="${OAI_POINTS:-$oai_images/bonefinder_pts}"
if [[ "$action" == train && -z ${DEBUG:-} ]]; then
    source "$root/scripts/methods/baseline.sh"
    baseline_clean_checkout "$root"
    if [[ "$device" == cuda* ]]; then baseline_check_gpu "$PY"; fi
fi
case "$action" in
    prepare)
        # Shared steps run only here, so parallel jobs never write the same files.
        "$PY" -m kneeoa.data.generate_cv_folds --restore
        "$PY" -m kneeoa.methods.densenet_drs.preprocessing prepare oai \
            --images "$oai_images" --points "$oai_points" --out "$roi/oai" ${SAMPLE:+--sample}
        # SAMPLE=1: local OAI subset only (skips knees without images, and MOST).
        if [[ -z ${SAMPLE:-} ]]; then
            "$PY" -m kneeoa.methods.densenet_drs.preprocessing prepare most --out "$roi/most"
        fi
        ;;
    train)
        "$PY" -m kneeoa.methods.densenet_drs.train --roi "$roi/oai" \
            --model "$model" --seed "$seed" --device "$device" --skip-complete ${DEBUG:+--debug} ${EPOCHS:+--epochs "$EPOCHS"} ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"}
        ;;
    test|test-ensemble)
        # OAI test, then MOST, as in ours.sh. Verified complete outputs are skipped.
        if [[ $action == test ]]; then mode=(--mode single --seed "$seed"); else mode=(--mode ensemble --seeds "${ensemble_seeds[@]}"); fi
        datasets=(oai most)
        if [[ -n ${DEBUG:-} ]]; then datasets=(oai); fi
        for dataset in "${datasets[@]}"; do
            "$PY" -m kneeoa.methods.densenet_drs.inference_k_fold --dataset "$dataset" --model "$model" "${mode[@]}" \
                --roi-root "$roi" --device "$device" --skip-complete ${DEBUG:+--debug}
        done
        ;;
esac
