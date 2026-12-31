# Tiulpin and Saarakkala (2020)

We adapted the [published method](https://pmc.ncbi.nlm.nih.gov/articles/PMC7697270/)
and [reference implementation](https://github.com/imedslab/KneeOARSIGrading/tree/fb5ddb7a2ff36dfb7b429a7b2739854d94568003)
for joint KL and OARSI grading. We trained the two networks in the
original ensemble (A and B) separately and evaluated each network and
their ensemble. We also trained a KL-only model with the same encoder
architecture as A to compare single-task and joint grading.

The [third-party notices](../THIRD_PARTY_NOTICES.md#kneeoarsigrading-2020)
describe the restrictions on commercial use of the original
KneeOARSIGrading code and pretrained OA grading models.

## Study design

Three networks per fold give **15 training runs** across five OAI folds.
The A+B ensemble reuses the selected A and B checkpoints from each fold.

| Configuration | Directory | Encoder | Training runs | Grading parameters |
| --- | --- | --- | ---: | ---: |
| KL-only | `kl` | SE-ResNet-50 | 5 | 26,049,269 |
| Joint A | `joint_a` | SE-ResNet-50 | 5 | 26,098,445 |
| Joint B | `joint_b` | SE-ResNeXt-50 32×4d | 5 | 25,570,317 |
| Joint A+B | `kl_oarsi` | A and B | 0 additional | 51,668,762 |

The original study used multiple visits and combined five checkpoints
per backbone for external testing. We used baseline radiographs and the
same [participant-level folds](experiments.md#cohorts) as the other models.
We selected one checkpoint per network in each fold. For each of the seven
heads, we **averaged the logits of A and B within the fold** and applied
softmax. We scored each fold separately on the same 1,794 OAI test knees
and 5,376 MOST knees, then reported the mean and population SD across folds.

Table II reports KL grading for all four configurations. On OAI, Figure 5
shows KL-only and A, and Figure S2 shows B. Figure S1 shows all four on
MOST. Tables III, S3 and S6 cover A, B and A+B for OARSI grading.

## Before training

1. Complete [steps 1–2 of the full study](reproduction.md#1-configure-the-study).
   In the example layout, set `tiulpin` to `baselines/t20/runs/tiulpin2020`
   and `most_cache` to `baselines/t20/inputs/most` in `experiment.json`
   **before** running `prepare`.
2. Use Bash at the root of a clean Git checkout. The launcher checks for
   local changes and untracked files and records the commit in `REVISION`.
   Keep data, weights and outputs outside the checkout.
3. Activate a Python 3.11 environment with the [method requirements](../requirements/tiulpin2020.txt)
   and [compatible CUDA builds of PyTorch and torchvision](environments.md#training-with-cuda). Set the
   [baseline paths](baselines.md#local-paths) for both HDF5 files, the
   original radiographs and BoneFinder landmarks. After activation,
   [check the interpreter, paths and GPU](baselines.md#check-the-active-environment).
   Training requires one visible CUDA GPU.

## Prepare the ImageNet weights

We initialized all three encoders with ImageNet weights. The KL-only model
and joint model A used [SE-ResNet-50](https://huggingface.co/smp-hub/se_resnet50.imagenet).
Joint model B used [SE-ResNeXt-50](https://huggingface.co/smp-hub/se_resnext50_32x4d.imagenet).
We did not use the original authors' pretrained OA grading models.

Place `se_resnet50.safetensors` and `se_resnext50_32x4d.safetensors`
in `$KNEEOA_RUNS/t20/weights/` and run the offline check below.
The [weight checker](../src/kneeoa/methods/tiulpin2020/weights.py) uses
the SHA-256 hashes in the [model loader](../src/kneeoa/methods/tiulpin2020/model.py).

```bash
weights="${KNEEOA_RUNS:?Set the baseline paths first}/t20/weights"
PYTHONPATH=src "$PY" -B -m kneeoa.methods.tiulpin2020.weights --weights "$weights"
```

To fetch missing files on a machine with internet access, append
`--download` to the second command. It uses `curl` over HTTPS and checks
each download before moving it into place. Both modes stop on an existing
file with an unexpected hash. Check its source before replacing it.
Expect two `Verified` lines before starting training.

## Train and evaluate

After [verifying the weights](#prepare-the-imagenet-weights), start the
[launcher](../scripts/methods/tiulpin2020/run.sh) in the same shell.
The parentheses keep the job settings local to this command.

```bash
(
  set -eu
  export JOB="${KNEEOA_RUNS:?Set the baseline paths first}/t20"
  export WEIGHTS="$JOB/weights"
  export WORKERS=2
  bash scripts/methods/tiulpin2020/run.sh all
)
```

The launcher restores the OAI split, builds and checks the knee crops
for both cohorts and runs a short CUDA training test on fold 3. It then
trains the 15 networks, evaluates all four configurations and verifies
the saved results. Each configuration produces ten prediction files
(five folds × two cohorts). A successful run prints
`Verified 10 MOST joint-logit files` and
`Verified 15 checkpoints and 40 prediction files`.

| Configuration | OAI KL | OAI OARSI | MOST KL | MOST OARSI |
| --- | --- | --- | --- | --- |
| KL-only | Initial run | — | Initial run | — |
| Joint A | Initial run | Initial run | Initial run | Saved during initial run |
| Joint B | Initial run | Initial run | Initial run | Saved during initial run |
| Joint A+B | Initial run | Initial run | Initial run | From A and B in `most-t20` |

If interrupted before `study_summary.json` appears, rerun `all` with the
same checkout, data, environment, GPU model and worker count. For each
network in each fold, the launcher checks `training.json` and the checkpoint
before reusing a completed training run. An unfinished network restarts
at epoch 1. The launcher recomputes predictions from the selected checkpoints.
If the summary already exists, [run the verification command](#verify-a-completed-study).

## Outputs and verification

Keep the entire job directory private. The main paths under `$KNEEOA_RUNS`
are shown below.

```text
t20/
├── REVISION
├── study_summary.json
├── weights/
├── splits_qc_v2/
├── inputs/
│   ├── oai/
│   └── most/
└── runs/tiulpin2020/
    ├── kl/
    ├── joint_a/
    ├── joint_b/
    └── kl_oarsi/
```

Each configuration stores [predictions](output_format.md#check-one-fold) and [metrics](output_format.md#verify-saved-metrics)
in `oai/` and `most/`. The three trained networks also have
`train/fold1/` through `train/fold5/` with `best.pt` and `training.json`.
In `kl_oarsi`, the checkpoint hashes in each `metrics.json` identify A and B
in that order.

### Read the results

Print the five-fold mean QWK × 100 for KL on both cohorts and the mean
of the six OAI OARSI QWKs. This reads the initial study summary, so it
works as soon as the Tiulpin 2020 run finishes.

```bash
python3 - "${KNEEOA_RUNS:?Set the baseline paths first}/t20/study_summary.json" <<'PY'
import json
import sys
from statistics import mean

with open(sys.argv[1]) as stream:
    results = json.load(stream)["results"]

print(f"{'Model':<10} {'OAI KL':>8} {'MOST KL':>9} {'OAI mean OARSI':>16}")
for name in ("kl", "joint_a", "joint_b", "kl_oarsi"):
    oai = results[name]["oai"]["summary"]
    most = results[name]["most"]["summary"]
    oai_kl = 100 * oai["kl"]["kappa"]["mean"]
    most_kl = 100 * most["kl"]["kappa"]["mean"]
    grades = [s["kappa"]["mean"] for h, s in oai.items() if h != "kl"]
    oarsi = f"{100 * mean(grades):.2f}" if grades else "N/A"
    print(f"{name:<10} {oai_kl:8.2f} {most_kl:9.2f} {oarsi:>16}")
PY
```

For example, the reported OAI mean OARSI QWKs were 76.06 for A, 77.25
for B and 77.77 for A+B. New training runs can yield different scores.

### Verify a completed study

Use the same clean checkout and Tiulpin 2020 environment. The
[verifier](../src/kneeoa/methods/tiulpin2020/verify.py) checks the training
and validation ID hashes against the fold assignments. It verifies the
selected checkpoints and recomputes the initial grading metrics for
**all four configurations** from the saved predictions.

```bash
(
  set -eu
  export JOB="${KNEEOA_RUNS:?Set the baseline paths first}/t20"
  bash scripts/methods/tiulpin2020/run.sh verify
)
```

The optional [classification script](experiments.md#individual-model-checks)
accepts `tiulpin2020/kl` and `tiulpin2020/kl_oarsi` (A+B) directly.
Use the summary or `verify` above for A and B individually.

## OARSI grading on MOST

The initial CUDA evaluation saves the seven heads of A and B in each
member's `most/joint_logits/` directory alongside the standard KL files.
Keep both directories, `inputs/most/` and all ten joint checkpoints.
In [step 4](reproduction.md#4-run-the-remaining-experiments), `most-t20`
checks both members, averages their logits within each fold and prepares
the OARSI results for A, B and A+B. The [checkpoint checks](most-oarsi.md#inference-checks)
use CUDA. For the original CPU and MPS comparisons, see the
[source of the manuscript predictions](most-oarsi.md#predictions-used-in-the-manuscript)
for the separate cross-device analysis.

## Compare results across models

For each OARSI feature in each cohort, we compared A, B, A+B and our
two joint configurations on the same knees. We included grade 0 and
excluded missing grades separately for each feature. The original
evaluation used balanced accuracy. Table S3 compares every model's
overall accuracy with the accuracy of always predicting grade 0, which
equals the proportion of eligible knees graded 0.

The [numerical analysis](numerics.md#numerical-stages-and-output-files)
writes results for both cohorts under the full study's output directory.

| File | Contents |
| --- | --- |
| `numbers/kl/kl_classification.csv` | KL grading for Table II |
| `numbers/oarsi/oarsi_classification.csv` | OARSI QWK, accuracy and weighted F1 for Tables III and S6 |
| `numbers/cohort/constant_predictors.csv` | Constant predictions for comparison with model accuracy in Table S3 |

## Input preparation

### Knee localization

The original implementation starts from localized PNGs. We reconstructed
the knee crops from DICOMs using [BoneFinder landmarks](inputs.md).
We centered each crop at the mean coordinates of the four landmarks below
and used the two tibial landmarks to align the tibial plateau horizontally.
Indices start at zero.

| Bone | Per knee | Bilateral file, left | Bilateral file, right |
| --- | --- | --- | --- |
| Femur | 12, 24 | 12, 24 | 86, 98 |
| Tibia | 47, 63 | 47, 63 | 121, 137 |

1. Read row and column spacing from `ImagerPixelSpacing` with `PixelSpacing`
   as the fallback. Invert MONOCHROME1 radiographs.
2. Extract the aligned 140 × 140 mm square at the finer native spacing.
   Clip valid pixels at the 5th and 99th percentiles, rescale linearly
   and fill pixels outside the radiograph with black.
3. Resize to 310 × 310 pixels by bilinear interpolation and round to uint8.
   Mirror right knees horizontally, preserving the anatomical labels.

The landmark indices, border handling and clipping details are choices
in our [preprocessing implementation](../src/kneeoa/methods/tiulpin2020/roi.py).

<details>
<summary>When ROI checksums differ across systems</summary>

The training host used OpenCV 4.13.0 and the local reference environment
uses 5.1.0. Builds can differ in how they round interpolated values.
Compare the source image, landmarks, spacing, transform and clipping
limits. Keep checksum validation enabled and use a fresh job directory
when rebuilding crops in another environment.

</details>

### Augmentation and normalization

We replicated the grayscale image across three channels. During training
we applied Gaussian noise (probability 0.5, gain up to 0.3), rotation
within ±10°, a random 300 × 300 crop and gamma correction (probability
0.5, range 0.5–1.5). Validation and testing used the center 300 × 300 crop.

For each fold, we used seed 42 and a separate pass over augmented OAI
training images in batches of 32, including the last partial batch.
We averaged the batch means and sample standard deviations separately
for each channel. The three networks shared these six values for OAI
training and validation and for testing on both cohorts.

## Model and training

### Grading heads and missing labels

Each encoder uses global average pooling. Each head applies dropout (0.5)
and a linear classifier. KL has five grades and each OARSI feature has four.
The joint networks output `KL, OSTL, OSFL, JSNL, OSTM, OSFM, JSNM`.
The [loss function](../src/kneeoa/methods/tiulpin2020/model.py) matches
heads to the [shared targets](output_format.md#knee-identifiers-and-grading-heads) by name
because the two orders differ.

The original study excluded incomplete readings. We retained knees with
partially available OARSI grades. For each head, we averaged cross-entropy
over valid grades in the batch, excluding missing values (`-999`). A head
with no valid grades contributed zero. Joint training averaged all seven
head losses with equal weights. KL-only training used the KL loss alone.

### Training schedule

We trained each network with seed 42, Adam and weight decay 0.0001.
We shuffled the training knees without replacement or class weighting
and used batches of 32, dropping the final incomplete batch.

| Epochs | Trainable parameters | Learning rate |
| --- | --- | ---: |
| 1 | Classification heads | 0.01 |
| 2 | Encoder and heads | 0.001 |
| 3–20 | Encoder and heads | 0.0001 |

Encoder batch normalization statistics continued to update in epoch 1.
We selected the earliest epoch with the lowest mean validation batch loss
(batch size 128, including the final partial batch) and used the selected
checkpoint for both cohorts.

## Tests

From the repository root in the Tiulpin 2020 environment, run the CPU
tests with synthetic inputs. They cover cropping, augmentation, label
mapping, missing grades, the training schedule, checkpoint selection
and ensemble predictions. They require no study data or pretrained weights.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_tiulpin2020*.py' -v
```

For the [full test suite](training-revisions.md#full-test-suite), use
the publication environment with HCGN restored.
