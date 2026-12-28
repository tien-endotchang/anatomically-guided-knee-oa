#!/usr/bin/env bash
# One job per call, so the test job can run on another GPU after training:
#   bash scripts/methods/hcgn.sh prepare    # run once, first
#   bash scripts/methods/hcgn.sh train
#   bash scripts/methods/hcgn.sh test       # OAI test, then MOST
set -euo pipefail
usage() { echo 'Usage: bash scripts/methods/hcgn.sh {prepare | train | test}  (DEBUG=1 with SAMPLE=1: local knees, all five folds)' >&2; exit 2; }
[[ $# == 1 ]] || usage
action=$1
case "$action" in prepare|train|test) ;; *) usage ;; esac
root="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python}"
device="${DEVICE:-cuda}"
roi="${ROI_DIR:-$root/runs/hcgn/inputs}"
oai_images="${OAI_IMAGES:-${OAI_ROOT:-$HOME/kneeoa-data/oai}/V00}"
oai_points="${OAI_POINTS:-$oai_images/bonefinder_pts}"
most="${MOST_ROOT:-$HOME/kneeoa-data/most}"
case "$action" in
    prepare)
        # Shared steps run only here, so parallel jobs never write the same files.
        "$PY" -m kneeoa.data.generate_cv_folds --restore
        "$PY" -m kneeoa.methods.hcgn.preprocessing prepare oai \
            --images "$oai_images" --points "$oai_points" --out "$roi/oai" ${SAMPLE:+--sample}
        # SAMPLE=1: local OAI subset only (skips knees without images, and MOST).
        if [[ -z ${SAMPLE:-} ]]; then
            "$PY" -m kneeoa.methods.hcgn.preprocessing prepare most \
                --images "$most/preprocess_Knee_Radiographs" --points "$most/preprocess_Points_Knee_Radiographs" --out "$roi/most"
        fi
        ;;
    train)
        "$PY" -m kneeoa.methods.hcgn.train_k_fold --roi "$roi/oai" --device "$device" --skip-complete \
            ${DEBUG:+--debug} ${EPOCHS:+--epochs "$EPOCHS"} ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"}
        ;;
    test)
        # OAI test, then MOST, as in ours.sh. Verified complete outputs are skipped.
        datasets=(oai most)
        if [[ -n ${DEBUG:-} ]]; then datasets=(oai); fi
        for dataset in "${datasets[@]}"; do
            "$PY" -m kneeoa.methods.hcgn.inference_k_fold --dataset "$dataset" \
                --roi-root "$roi" --device "$device" --skip-complete ${DEBUG:+--debug}
        done
        ;;
esac
