#!/usr/bin/env bash
# Run in a clean checkout. No subject-level split files, network access or GPU required.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
python3 -B tools/setup_hcgn.py --check
unset KNEEOA_SPLIT_DIR KNEEOA_OAI_H5 KNEEOA_MOST_H5 KNEEOA_RUNS
for path in manifests/oai/qc_v2/{splits,cv_folds}.json
do
    if [[ -e "$path" ]]; then
        echo "Use a clean checkout for synthetic tests or run unittest directly for private QC." >&2
        exit 1
    fi
done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export HF_HUB_OFFLINE=1
for entry in command_reproduce.sh command_explainability.sh command_publication.sh
do
    bash -n "$entry"
    bash "$entry" --help >/dev/null
done
python3 -B -m kneeoa.evaluation.most_oarsi --help >/dev/null
python3 -B -m kneeoa.evaluation.most_export --help >/dev/null
python3 -B -m kneeoa.numerics.most_overlap --help >/dev/null
python3 -B -m unittest discover -s tests -v
