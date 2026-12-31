# Effect of anatomical patch placement

We compared anatomically-focused patches with a regular grid of 41 equally
sized patches (Grid41) on OAI. Both approaches use the same BoneFinder
landmarks to locate the knee. Grid41 uses four landmarks to position and
align the grid. Our [primary models](p0.md) use individual landmarks along
the femoral and tibial contours as patch centers (Figure 2, panels c and d).

## Grid geometry

The [grid](../src/kneeoa/methods/ours/grid41.py) has nine columns and
five rows. Omitting the four corners leaves 41 centers per knee.

- **Center.** Average the coordinates of femoral landmarks 12 and 24
  and tibial landmarks 47 and 63 (zero-based indices).
- **Orientation.** Align the rows with the tibial plateau along the line
  from landmark 47 to 63. The columns are perpendicular to that line.
- **Spacing.** Use one eighth of the distance between landmarks 47 and 63
  along both axes.

Patch edges stay parallel to the original image axes. Both placements use the same
[patch extraction procedure](../src/kneeoa/methods/ours/preprocessing/patch_extraction.py)
and crop size. We resize each patch to 16 × 16 pixels and flip left-knee
patches horizontally.

## Before training

For Grid41 alone, complete [steps 1–3 of the input guide](inputs.md#1-install-the-software)
and keep the Python 3.11 environment, `KNEEOA_OAI_H5` and `KNEEOA_SPLIT_DIR`
from the [split check](inputs.md#3-restore-the-oai-split).

**Grid41 requires the original bilateral radiographs and BoneFinder landmarks
for all 4,504 eligible OAI participants** (3,602 development and 902 test).
The anatomical HDF5 file contains cropped patches. You still need the
original images to extract patches at new locations.

You can train Grid41 independently. For the [paired comparison](#compare-the-two-placements)
in Tables VI and S7, you also need the [seed-42 anatomical models](p0.md#train-and-evaluate-on-oai).
For the full study, use [`grid-check` in step 2](reproduction.md#check-grid41-before-training)
and skip the standalone commands below. That check verifies the
[DICOM headers for the baselines and attribution](inputs.md#oai-dicom-headers-for-the-full-study)
and prepares `$out/grid/cache/` on CPU before baseline training.
The standalone Grid41 check uses image dimensions and landmark coordinates
in pixels. It does not require physical spacing or attribution identifiers.
In [step 4](reproduction.md#4-run-the-remaining-experiments),
`p0` trains the anatomical models and `grid` reuses the verified cache to train Grid41.

## Train and evaluate on OAI

### Verify patch extraction

Run from the root of a Git checkout in Bash. Replace `/path/to/oai` with
the [OAI directory](inputs.md#match-each-image-to-its-landmarks-and-grades).
Choose a new private output directory separate from your anatomical run.
Keep these variables in the same shell.

```bash
oai="/path/to/oai"
images="$oai/images"
points="$oai/points"
grid="$HOME/kneeoa-private/grid-01"

bash scripts/methods/ours_grid41.sh check \
  --images "$images" --points "$points" --out "$grid"
```

On the first run, `check` reconstructs the anatomical patches on CPU and
compares them with the stored patches to verify the source image, knee
side, scale and preprocessing. It then extracts the Grid41 patches, copies
the reference grades and verifies the same participant-level folds.
The check stops if reconstruction fails or a grid extends outside the image.

Expect `Verified 41-patch grid and anatomical replay on the same folds`.
Later runs verify and reuse `cache/grid.h5`. The cache records the source
HDF5 checksum, split, code revision and paths to the images and landmarks.
Use a fresh output directory if any source files change, even at the same paths.

### Train both models

After the check passes, select [one CUDA GPU](environments.md#devices-and-training)
for training. Keep any GPU allocation set by the scheduler. Use the same
[grading device](p0.md#grading-device-and-verification) as for anatomical
patches. The default `--mil-inference-device auto` prefers CUDA.

```bash
(
  set -eu
  bash scripts/methods/ours_grid41.sh all \
    --images "$images" --points "$points" --out "$grid"
)
```

The [launcher](../src/kneeoa/methods/ours/grid_study.py) trains a KL-only
model and a joint KL and OARSI model from scratch with seed 42 on the same
five OAI folds (ten runs). Within each task, we kept the architecture,
[training settings](p0.md#training-settings) and [checkpoint selection](p0.md#checkpoint-selection)
fixed across placements. We computed normalization statistics separately
for each placement from the training patches in each fold.

Expect `Grid41 verified 10 training folds and 10 OAI test predictions`.
After an interruption, repeat the same stage with the verified grid
cache. Grid41 follows the [P0 rules for resuming folds and changing GPUs](p0.md#resume-training).
In the original study, we ran Grid41 inference on CUDA and the corresponding
anatomical models on CPU.

## Read the Grid41 results

The standalone commands write to `$grid`. In the full workflow, use
`grid="$out/grid"` with `out` set to the study run directory.

| Path under `$grid/` | Contents |
| --- | --- |
| `cache/grid.h5` and `cache/verified.json` | Private Grid41 patches, centers, grades and cache verification records |
| `P0_kl_s42/attempt_01/ours/kl/` | KL-only checkpoints in `train/` and five test prediction files in `oai/` |
| `P0_kl_oarsi_s42/attempt_01/ours/kl_oarsi/` | Joint checkpoints and predictions in the same layout |
| `oai_summary.csv` | Five-fold means and population SDs for KL and the six OARSI features |
| `grid_complete.json` | Completion record and summary checksum |

To reproduce the [Grid41 scores in Table VI](#interpret-the-comparison),
multiply the raw quadratic weighted kappa (QWK) values by 100. The command
below gives equal weight to the six unrounded OARSI scores.

```bash
python3 - "${grid:?Set grid to the Grid41 run directory}/oai_summary.csv" <<'PY'
import csv
import sys
from statistics import mean

with open(sys.argv[1], newline="") as f:
    scores = {(r["task"], r["head"]): float(r["kappa"]) for r in csv.DictReader(f)}

features = ("jsnl", "jsnm", "ostl", "osfl", "ostm", "osfm")
oarsi = mean(scores["kl_oarsi", head] for head in features)
print(f"KL-only KL QWK = {100 * scores['kl', 'kl']:.2f}")
print(f"Joint KL QWK = {100 * scores['kl_oarsi', 'kl']:.2f}")
print(f"Joint mean OARSI QWK = {100 * oarsi:.2f}")
PY
```

## Compare the two placements

The standalone `all` command produces Grid41 scores only. The
[full study workflow](reproduction.md#4-run-the-remaining-experiments)
uses the predictions from both placements in its `numbers` stage.
The [paired analysis](../src/kneeoa/evaluation/grid_ablation.py) checks
that knee IDs, reference grades and missing grades match in all five folds.

Look under `$out/numbers/grid/` for the [comparison files](reproduction.md#5-find-and-verify-the-results).
Their QWK values already use the paper's ×100 scale.

| File | Rows to use |
| --- | --- |
| `grid_comparison.csv` | For Table VI panels A and B, select `head=kl` and `task=kl` or `task=kl_oarsi`, respectively. The six OARSI rows give Table S7. |
| `grid_contrasts.csv` | For Table VI panel C, select `contrast=OARSI macro` for the mean difference across the six features and its CI. |

Use `delta`, `low` and `high` for the paired difference and its pointwise
95% CI. For the two mean OARSI scores in panel C, average `grid_kappa_mean`
and `anatomical_kappa_mean` separately over the six OARSI rows.

## Interpret the comparison

We evaluated all four models on the same 1,794 OAI test knees. Both joint
models used the same knees with valid grades for each feature (1,794 per
JSN feature and 1,134 per osteophyte feature).

| OAI outcome | Grid41 | Anatomical | ΔQWK [95% CI] |
| --- | ---: | ---: | ---: |
| KL-only model, KL | 76.83 | 80.26 | +3.42 [2.21, 4.67] |
| Joint model, KL | 77.03 | 79.87 | +2.85 [1.61, 4.06] |
| Joint model, mean OARSI | 65.32 | 69.11 | +3.79 [2.76, 4.82] |

Scores are five-fold means (QWK × 100).
We calculated anatomical minus Grid41 differences before rounding.
For the [paired 95% CIs](numerics.md#paired-bootstrap-confidence-intervals),
we resampled the 902 test participants with replacement 10,000 times,
keeping each participant's eligible knees and predictions across models
and folds together. We used the same draws across all six features for
the mean OARSI difference.

Anatomical placement improved all three outcomes in every fold. All six
OARSI features had higher five-fold mean QWKs. These results compare the
two placements on OAI with seed 42. The intervals are conditional on the
trained models. We did not evaluate Grid41 on MOST.
