# Train and evaluate the baselines

This guide covers [step 3 of the full study](reproduction.md#3-train-and-evaluate-the-baselines).
Complete [steps 1–2](reproduction.md#1-configure-the-study) first. Then set
the [local paths](#local-paths), [run all four studies](#run-the-four-baseline-studies)
and [return to step 4](#connect-the-outputs-to-the-study).

## Baseline models

The four baseline families account for ten of the fourteen KL grading
configurations in Table II. We trained all models on the same five
[participant-level OAI folds](experiments.md#cohorts) and evaluated them
on the same held-out OAI and MOST cohorts. All methods used the same
BoneFinder landmarks for knee localization. Each method used its own
image crops and preprocessing.

| Method | Single models | Ensemble within each fold |
| --- | --- | --- |
| HCGN | KL-only | None |
| AntonyCNN and DenseNet121 | AntonyCNN and DenseNet121 | DenseNet121-DRS |
| Tiulpin 2018 | Seed 42 | Seeds 21, 42 and 84 |
| Tiulpin 2020 | KL-only, joint A and joint B | Joint A+B |

For Tiulpin 2020, A uses SE-ResNet-50 and B uses SE-ResNeXt-50.
We evaluated both separately and averaged their logits for A+B.
The [attribution comparison](hirescam.md#models-and-attribution-targets)
uses the three-member Tiulpin 2018 ensemble.

## Local paths

Use Bash at the root of a clean Git checkout. Keep the same checkout
throughout the study. Use the launchers in the training guides below.
The [archived launchers](../archive/v1.0.0/README.md) use older paths
and server settings. The current launchers use the active environment
and the GPU assigned to the job. They do not install packages or select
a physical GPU.

### Restore the study paths in a new shell

Skip this block if you still have the variables from
[step 2](reproduction.md#2-prepare-the-cohorts-and-restore-the-oai-split).
Otherwise, adjust `private`, `job` and `out` to match the completed preparation
and run this block once per shell. It reads the saved settings and leaves
the patches and split unchanged.

```bash
private="$HOME/kneeoa-private"
job="$private/experiment.json"
out="$private/run-01"

quantus_device="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["device"])' "$out/job.json")" &&
KNEEOA_OAI_H5="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["oai"])' "$out/inputs.json")" &&
KNEEOA_MOST_H5="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["most"])' "$out/inputs.json")" &&
export KNEEOA_OAI_H5 KNEEOA_MOST_H5 KNEEOA_SPLIT_DIR="$out/splits"
```

### Set the image and landmark paths

Use the same images and landmarks as the patch models. For the
[example data layout](inputs.md), run the following in the same shell.
For other layouts, set the four input variables to the corresponding
absolute paths. The launchers read these variables separately from
`experiment.json`.

```bash
umask 077
oai="$private/licensed/oai"
most="$private/licensed/most"
export OAI_IMAGES="$oai/images"
export OAI_POINTS="$oai/points"
export MOST_IMAGES="$most/images"
export MOST_POINTS="$most/points"
export KNEEOA_RUNS="$private/baselines"
mkdir -p "$KNEEOA_RUNS"
```

Set **both** `MOST_IMAGES` and `MOST_POINTS`. They take precedence over
`MOST_ROOT`. Setting only one stops preprocessing. To reuse the older
layout, unset both variables and set `MOST_ROOT` to the parent of
`preprocess_Knee_Radiographs` and `preprocess_Points_Knee_Radiographs`.
Existing symbolic links still work.

On a repeat run, each method checks its saved crop files against the
cache records. These checks do not compare the crops with new raw inputs.
If you change the source data, use a fresh run directory and rebuild the
caches.

### Check the active environment

Activate the [Python environment for the method](environments.md#baseline-environments) and
[expose one CUDA GPU](environments.md#devices-and-training). Repeat this
block after each activation and resolve any errors before training.
The launchers use `PY` to select the interpreter. `DEVICE` selects CUDA
for HCGN, AntonyCNN and DenseNet121. Leave `quantus_device` unchanged
for step 4.

```bash
export PY="$(command -v python3)"
export DEVICE=cuda
unset DEBUG SAMPLE EPOCHS BATCH_SIZE
(
  set -eu
  for path in "$KNEEOA_OAI_H5" "$KNEEOA_MOST_H5" \
              "$KNEEOA_SPLIT_DIR/splits.json" "$KNEEOA_SPLIT_DIR/cv_folds.json"
  do
    if [[ ! -f "$path" ]]; then
      echo "Missing file $path" >&2
      exit 1
    fi
  done
  for path in "$OAI_IMAGES" "$OAI_POINTS" "$KNEEOA_RUNS"
  do
    if [[ ! -d "$path" ]]; then
      echo "Missing directory $path" >&2
      exit 1
    fi
  done
  PYTHONPATH=src "$PY" - <<'PYTHON'
import sys
import torch
from kneeoa.data.most_paths import most_sources

most_sources()
print("Python", sys.executable)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    sys.exit("Training requires one visible CUDA GPU.")
print("GPU", torch.cuda.get_device_name(0))
PYTHON
)
```

## Run the four baseline studies

Run the four studies in any order. For each one, activate its environment,
[check the inputs and GPU](#check-the-active-environment) and run the
linked commands. Confirm that they finish successfully.
Paths below are relative to `$KNEEOA_RUNS`.

| Training guide | What to check after evaluation |
| --- | --- |
| [HCGN](hcgn.md#running) | Both `hcgn/kl/oai/` and `hcgn/kl/most/` contain five prediction files, `metrics.json` and `completed.json`. |
| [AntonyCNN and DenseNet121](densenet_drs.md#running) | [Check all three configurations](densenet_drs.md#check-the-three-configurations) on OAI and MOST. Keep the additional seed-21 and seed-84 [outputs](densenet_drs.md#outputs). |
| [Tiulpin 2018](tiulpin2018.md#train-and-evaluate) | The launcher verifies the single model and ensemble and writes `t18/study_summary.json`. |
| [Tiulpin 2020](tiulpin2020.md#before-training) | The launcher writes `t20/study_summary.json` and then prints `Verified 15 checkpoints and 40 prediction files`. |

## Connect the outputs to the study

The [example configuration](reproduction.example.json) uses the paths below,
relative to `experiment.json`. If you chose a different layout, check that
your outputs match the paths you set in [step 1](reproduction.md#1-configure-the-study).

| Key | Path for the commands in these guides |
| --- | --- |
| `hcgn` | `baselines/hcgn/kl` |
| `antony` | `baselines/densenet_drs/antonycnn/kl` |
| `dense` | `baselines/densenet_drs/densenet121/kl` |
| `drs` | `baselines/densenet_drs/densenet121_drs/kl` |
| `scheme` | `baselines/t18/runs/scheme_c` |
| `tiulpin` | `baselines/t20/runs/tiulpin2020` |
| `most_cache` | `baselines/t20/inputs/most` |

The two Tiulpin launchers restore the same OAI folds in their own job
directories using the public split index and the same OAI HDF5 file.
Both check the split against the study protocol.

Reactivate the publication environment and continue with
[step 4](reproduction.md#4-run-the-remaining-experiments). Its `check`
stage verifies the 100 baseline prediction files used in Table II
(ten configurations × five folds × two cohorts), reference grades,
split records, model pairing and the ten Tiulpin 2020 MOST member files.
It also checks OAI images and landmarks for both development and test participants.
Keep the training records, checkpoints,
ROI caches and predictions private. The MOST OARSI and attribution
analyses reuse these files.

## Optional checks of saved predictions

You can recompute grading metrics without loading checkpoints or
training models. These commands check eight baseline configurations
for KL on both cohorts. They also check OARSI on OAI for Tiulpin 2020
A+B. The full workflow additionally evaluates A and B separately and
checks [MOST OARSI predictions](most-oarsi.md#prepare-the-scoring-files).

Activate the [evaluation environment](environments.md#environments-by-task). The commands
assume the example layout. Choose a new report directory each time.

```bash
(
  set -e
  export PY="$(command -v python3)"
  private="${private:-$HOME/kneeoa-private}"
  base="$private/baselines"
  reports="$private/baseline-check-01"
  bash scripts/evaluation/classification.sh --runs "$base" --check \
    --models hcgn/kl densenet_drs/antonycnn/kl densenet_drs/densenet121/kl \
    densenet_drs/densenet121_drs/kl --out "$reports/cnn"
  bash scripts/evaluation/classification.sh --runs "$base/t20/runs" --check \
    --models tiulpin2020/kl tiulpin2020/kl_oarsi --out "$reports/t20"
  for variant in ensemble single; do
    bash scripts/evaluation/classification.sh --check --models tiulpin2018/kl \
      --runs "$base/t18/runs/scheme_c/results/$variant" --out "$reports/t18-$variant"
  done
)
```

Each of the four report directories contains `results.json` and
`table_ii.csv`. The `t20` directory also contains `table_iii.csv` for OAI
OARSI grading. The `--check` option compares the recomputed metrics with
the saved `metrics.json` files. See the [grading guide](experiments.md#output-files)
and [task directories](output_format.md#locate-the-task-directories) for details.
