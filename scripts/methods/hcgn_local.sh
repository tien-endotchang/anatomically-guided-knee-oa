#!/usr/bin/env bash
# Local dry run of the three Mario jobs on the local DICOMs, all five folds, on CPU,
# so runs/ has the same layout as on Mario. Each fold needs local train and validation
# knees: python -m kneeoa.methods.hcgn.debug --images data/OAI/V00 lists what to copy.
# Activate your Python environment first, then from the repository root:
#   bash scripts/methods/hcgn_local.sh
#   SKIP_TESTS=1 bash scripts/methods/hcgn_local.sh    # skip the unit tests (slow on CPU)
# Writes to a new runs/local_hcgn_<time>/ each time. MOST is skipped (no local MOST data).
# ConvNeXt-T downloads its ImageNet-22k weights once into <job>/torch_home.
set -euo pipefail
# tee hides the terminal from Python: pass its width on so the progress bar stays on one line.
export COLUMNS="${COLUMNS:-$(tput cols 2>/dev/null || echo 80)}"
umask 077
cd "$(dirname "$0")/../.."

data=data/OAI
h5=$(ls "$data"/*all_feature*.h5 2>/dev/null | head -n 1)
[[ -n "$h5" ]] || { echo "No *all_feature*.h5 in $data" >&2; exit 1; }
job="$PWD/runs/local_hcgn_$(date +%Y%m%d_%H%M%S)"
export KNEEOA_OAI_H5="$PWD/$h5"
export KNEEOA_RUNS="$job"
export KNEEOA_SPLIT_DIR="$job/splits_qc_v2"
export TORCH_HOME="$job/torch_home"
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
PY=${PY:-python}
images="$PWD/$data/V00"
roi="$job/inputs"
debug=(--debug --device cpu --workers 0)
mkdir -p "$job/logs"
git rev-parse HEAD > "$job/REVISION"
echo "Output: $job"

# Same job names as command_hcgn.txt, one log each.
run() {
    local name=$1; shift
    echo "== $name"
    "$@" 2>&1 | tee -a "$job/logs/$name.log"
}

prepare() {
    if [[ -z ${SKIP_TESTS:-} ]]; then "$PY" -m unittest tests.test_hcgn; fi
    "$PY" -m kneeoa.data.generate_cv_folds --restore
    "$PY" -m kneeoa.methods.hcgn.debug --images "$images" | tee /dev/stderr | grep -q "^Ready"
    "$PY" -m kneeoa.methods.hcgn.preprocessing prepare oai \
        --images "$images" --points "$images/bonefinder_pts" --out "$roi/oai" --sample
}
train() {
    "$PY" -m kneeoa.methods.hcgn.train_k_fold --roi "$roi/oai" --epochs 2 --batch-size 4 \
        --out "$job/hcgn/kl/train" "${debug[@]}"
}
test_oai() {
    "$PY" -m kneeoa.methods.hcgn.inference_k_fold --dataset oai --roi-root "$roi" \
        --runs "$job" --skip-complete "${debug[@]}"
}

run prepare prepare
run train train
run test test_oai

echo "Done. Open $job"
