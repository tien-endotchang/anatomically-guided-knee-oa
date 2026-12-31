# Positive HiResCAM and Quantus

We compared our [KL-only and joint MIL models](p0.md) (one network each, seed 42)
with the [Tiulpin 2018 ensemble](tiulpin2018.md#single-model-and-ensemble)
on the OAI test set.

- **Tables IV and S4** relate KL heatmap intensity to reference OARSI
  grades in 786 knees from 524 participants with reference KL grades 2–4.
- **Table V** reports four Quantus metrics for the full test cohort
  (1,794 knees from 902 participants). **Table S5** adds paired differences,
  results for KL 2–4 and valid faithfulness counts.

For newly trained models, [run the attribution stages](#run-the-pipeline).
If you already have numerical results, [read the CSVs](#reading-the-numerical-exports).

## Models and attribution targets

For each knee and fold, we explained the logit of **each model's own
predicted KL grade** on the unperturbed input, even when incorrect.
We used only the KL head for attribution. The joint model's OARSI heads
provided auxiliary supervision during training.

For Tiulpin 2018, we summed the logits from seeds 21, 42 and 84 within
each fold. The grade with the highest summed logit was the target for all
three networks. We averaged their positive maps to obtain one map per knee
and fold.

To select the target for both analyses, we recomputed each prediction
on the unperturbed input during attribution. In the original study,
all 17,940 MIL predictions matched the saved grading predictions. Three
of 8,970 Tiulpin 2018 predictions differed, including one in the KL 2–4
subset (supplement p. 4).

## Run the pipeline

[Step 4 of the independent workflow](reproduction.md#4-run-the-remaining-experiments)
already includes these stages. To run them separately, start in Bash at the
repository root with the publication environment and the original
[`job`, `out` and `quantus_device`](reproduction.md#1-configure-the-study).
You need the restored OAI split, radiographs, landmarks, HDF5 file and
the OAI checkpoints and predictions from `p0` and
[Tiulpin 2018](tiulpin2018.md#train-and-evaluate).

Keep all study data and outputs private. The authors' original study files
use a [separate workflow](#archived-models).

### Reconstruct inputs and compute heatmaps

Run [`grid-check`](reproduction.md#check-grid41-before-training) before training
to catch [missing or incompatible DICOM fields](inputs.md#oai-dicom-headers-for-the-full-study)
early. Each of the 902 test radiographs has one participant ID and one image
UID, even when both knees are eligible. Tiulpin 2018 uses pixel spacing to
crop a 140 mm square. The anatomical masks use one scale to convert pixel
distances to mm, so the two spacing values must be equal.

`prepare-cam` splits bilateral BoneFinder landmarks into per-knee files
in `$out/cam-points/`. It reconstructs the grading inputs from the
radiographs and landmarks and records the geometry for projecting maps
back onto each radiograph. It reads the OARSI grades from the HDF5 file
and checks the KL grades, MIL patch order and pixels against that file.

```bash
(
  set -eu
  for stage in prepare-cam hirescam
  do
    bash command_reproduce.sh "$stage" --config "$job" --out "$out" --quantus-device "$quantus_device"
  done
)
```

Expect `Verified 902 radiographs and 1,794 knees` followed by
`Clean fold 1 verified` through `Clean fold 5 verified`. The CPU computes
the unperturbed logits, targets and maps in `$out/cam/private/clean1.npz`
through `clean5.npz`.

### Measure attribution and run Quantus

**Optional pilot.** After `hirescam`, test one perturbation block per
model in fold 1. The pilot writes to `$out/cam/private/pilot/`.

```bash
KNEEOA_SPLIT_DIR="$out/splits" bash command_explainability.sh pilot --refit \
  --config "$out/images.json" --out "$out/cam" --device "$quantus_device"
```

**Full analysis.** Run both stages even if the pilot succeeded.

```bash
(
  set -eu
  for stage in anatomy quantus
  do
    bash command_reproduce.sh "$stage" --config "$job" --out "$out" --quantus-device "$quantus_device"
  done
)
```

Under `$out/cam/private/`, `anatomy` saves compartment and region means
under native coverage in `anatomy.npz`. The `quantus` stage saves scores
in `perturbations/`. Run one stage at a time. To reuse [cached results](../src/kneeoa/explainability/fingerprint.py),
rerun the interrupted stage with the same inputs, code, environment and device.
`prepare-cam` checks the full input cache, `hirescam` checks each fold and
`quantus` checks each block of perturbations. They reuse only complete
outputs with matching checksums. Rerun `anatomy` as a whole.

Quantus supports `cpu`, `cuda` and `mps`. We used Apple MPS for the original
perturbation analysis. On unperturbed inputs, all 26,910 MPS predictions
agreed with the recomputed CPU targets. Map values can differ slightly
across devices.

### Calculate the manuscript estimates

**The paper uses [10,000 participant bootstrap resamples](numerics.md#paired-bootstrap-confidence-intervals)**
for pointwise 95% confidence intervals on paired differences. The `coverage`
and `quantus` numerical stages compute these intervals. The `coverage` stage
also evaluates common coverage. The intermediate comparisons in
`$out/cam/statistics/` use 2,000 draws.

If `numbers` is complete, set `numbers="$out/numbers"` and
[read the results](#reading-the-numerical-exports). To compute only the
two attribution analyses, use a fresh directory and keep `$out/inputs.json`
with its `refit` field unchanged.

```bash
numbers="$out/attribution-numbers-01"
(
  set -eu
  export KNEEOA_SPLIT_DIR="$out/splits"
  for stage in coverage quantus
  do
    PYTHONPATH=src python3 -m kneeoa.numerics "$stage" --config "$out/inputs.json" --out "$numbers"
  done
  PYTHONPATH=src python3 -m kneeoa.numerics verify --out "$numbers"
)
```

Expect `Verified coverage` and `Verified quantus`. These two stages
supply the CSVs below. [Rendering the full set of tables](publication.md#generate-tables-and-confusion-matrices)
requires all eight numerical stages.

## Methods and display

[Positive HiResCAM](../src/kneeoa/explainability/cam.py) multiplies each
activation by the local gradient of the target logit, sums over channels
and takes the positive part. In both MIL models, we used the 4 × 4 feature
maps after the final batch normalization and before ReLU. We backpropagated
through gated attention to retain spatial variation in the gradients.

In Tiulpin 2018, global average pooling of the 10 × 10 feature maps
followed by a linear classifier makes each channel's gradient spatially
constant. At this layer, HiResCAM and Grad-CAM are mathematically equivalent
for the same target. We verified numerical agreement across all five folds.
We computed positive HiResCAM from the checkpoints independently of the
Tiulpin 2018 launcher's Grad-CAM exports.

You can run the [equivalence test](../tests/test_hirescam.py) on synthetic
inputs without study data or trained weights.

```bash
PYTHONPATH=src:tests python3 -m unittest test_hirescam.TestAttribution.test_scheme_c_equals_autograd
```

We used bilinear interpolation to resize each map to the model's input resolution.

| Analysis | Maps and order of averaging |
| --- | --- |
| Anatomical associations | Project each fold's maps onto the radiograph, average overlapping values and divide each nonzero whole-knee map by its maximum. Average the five maps before measuring attribution. |
| Quantus | Keep the maps at input resolution before projection. Normalize by one maximum across the knee's 41 MIL patches or two Tiulpin 2018 patches. Score each fold separately, then average the five fold means. |

For display only, we applied Gaussian smoothing to the five-fold mean and
divided it by its new maximum (Figures 1 and 7). For a nominal patch width
`d` in image pixels, the Gaussian standard deviation is `(round(d) − 1) / 8`
pixels. The patch overlays in Figure 1 show one fold. Only the radiograph
panels require the [private selection of nine knees](publication.md#figure-numbering-and-private-materials).

### Compartment-level and region-level associations

We pooled knees with definite radiographic OA (reference KL 2–4).
All 786 knees had complete OARSI grades. The line through landmarks 18
and 55 separates the medial and lateral compartments. Within each
compartment, the [anatomical masks](../src/kneeoa/explainability/geometry.py)
define one joint space narrowing (JSN) region and two osteophyte (OS)
regions, one femoral and one tibial (Figure 4 and supplement p. 2).

Because the models cover different parts of the radiograph, we averaged
attribution within each compartment or region over two sets of pixels.
**Native coverage** uses the pixels covered by the model being evaluated
(Table IV and Table S4, panel A). **Common coverage** uses only pixels
covered by all three models (Table S4, panel B). We included covered pixels
with zero attribution and kept the original heatmap scale in both analyses.

- **Table IV, panel A.** To assess whether the more severely affected side
  received greater attribution, we calculated medial minus lateral differences
  in mean attribution and severity. Severity was the JSN grade or the sum
  of the femoral and tibial OS grades on each side. We calculated Spearman's
  rank correlation between the two differences. We excluded knees with equal
  scores on both sides for each measure separately, leaving 616 for JSN
  and 637 for OS.
- **Table IV, panel B.** For each region, we calculated Spearman's rank
  correlation between mean attribution and the corresponding OARSI grade
  across all 786 knees, including those with equal severity on both sides.

The [coverage analysis](../src/kneeoa/numerics/coverage.py) reranks the
observations in each participant resample and assigns midranks to ties.

### Quantus metrics

We [adapted four metrics](../src/kneeoa/explainability/perturb.py) from
Quantus v0.6.0. We kept the initial predicted grade fixed for faithfulness
and sensitivity.

| Measure | CSV metric | Calculation |
| --- | --- | --- |
| Sparseness | `sparseness` | Gini coefficient of the attribution values. |
| Faithfulness | `faithfulness` | Within-knee Pearson correlation between removed attribution mass and the drop in predicted-class probability across 100 masks. |
| Sensitivity | `avg_sensitivity` | Mean relative L2 change in attribution over ten draws of uniform noise within ±0.005. We clipped noisy inputs to [0, 1] before standardization. |
| Cross-class SSIM | `random_logit_ssim` | Compare each patch's map for the predicted grade with its maps for all four other grades using 7 × 7 windows. Average over comparisons and patches. |

For each faithfulness mask, we sampled input pixels uniformly without
replacement and set them to the training mean. Each mask covered 256 of
10,496 input pixels for MIL or 816 of 32,768 for Tiulpin 2018.

For each metric and fold, we averaged scores over knees with valid scores
for all three models. We report the mean and population SD of the five
equally weighted fold means. In each bootstrap resample, we calculated
[paired differences](../src/kneeoa/numerics/quantus.py) within folds
and averaged them across folds.

In the original study, 86 Tiulpin 2018 faithfulness scores across 33 knees
were undefined because the removed attribution mass or the probability
drop was constant across masks. We excluded each affected knee for all
three models in that fold for faithfulness only. This left 1,772–1,782
knees per fold. Counts may differ for newly trained models.

## Reading the numerical exports

Use the `numbers` directory from [the numerical step](#calculate-the-manuscript-estimates)
or the [author workflow](publication.md#author-workflow). Paths below
are relative to `$numbers/`. For paired contrasts, select `model_a=Joint`
and `model_b=KL-only` or `Tiulpin 2018`. Differences use unrounded values.

| Result | CSV | Rows and columns |
| --- | --- | --- |
| Table IV and Table S4 correlations | `coverage/coverage_rho.csv` | `group=2-4`. Use `*_native` for IV and S4 A, `*_common` for S4 B. |
| Table IV interval directions and Table S4 differences | `coverage/coverage_paired.csv` | `group=2-4`. Read `delta`, `low` and `high` with the `native_` or `common_` prefix. |
| Shared area, supplement p. 2 | `coverage/coverage_area.csv` | `group=2-4`, `region=total`. Read `median` for `denominator=MIL` and `Tiulpin 2018`. |
| Table V and Table S5, panel C | `quantus/quantus_summary.csv` | `mean` and `fold_sd` for `group=all` and `group=2-4`, respectively. |
| Table S5, panels A and B | `quantus/quantus_contrasts.csv` | `delta`, `low` and `high` for `group=all` and `group=2-4`, respectively. |
| Table S5, panel D | `quantus/quantus_folds.csv` | `metric=faithfulness`. Read `n` per fold for `all` and `2-4`. |
| Undefined faithfulness scores | `quantus/quantus_validity.csv` | `invalid` counts missing knee–fold scores. The `per_fit` indices 0–4 correspond to folds 1–5. |
| Device check | `quantus/quantus_targets.csv` | `backend_class_changes` compares the perturbation backend with the CPU targets. |

Print the native correlations from Table IV and the five-fold means and
population SDs from Table V.

```bash
python3 - "$numbers" <<'PY'
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
rho = pd.read_csv(root / "coverage/coverage_rho.csv")
scores = pd.read_csv(root / "quantus/quantus_summary.csv")
cols = ["feature", "knees", "KL_native", "Joint_native", "Tiulpin_native"]
print(rho.loc[rho["group"] == "2-4", cols].to_string(index=False, float_format="{:.3f}".format))
print()
all_grades = scores.loc[scores["group"] == "all"]
for metric, rows in all_grades.groupby("metric", sort=False):
    print(metric, *(f"{r.model} {r.mean:.3f} ± {r.fold_sd:.3f}" for r in rows.itertuples()), sep="  ")
PY
```

## Archived models

<details>
<summary>Run attribution with the authors' original training and prediction records</summary>

The standalone commands check the [original MIL training records](p0.md#verify-the-original-study-checkpoints-optional).
The repository does not distribute the study weights. For new training
runs, use [the independent workflow](#run-the-pipeline).

Use the [publication environment](publication.md#check-the-software-without-study-data).
For attribution alone, you can install the [attribution dependencies](../requirements/quantus.txt)
in a separate Python 3.11 environment.

```bash
python3.11 -m venv .venv-hirescam
source .venv-hirescam/bin/activate
python3 -m pip install -r requirements/quantus.txt
```

Copy the [example configuration](hirescam.example.json) outside the
checkout. Skip this block if `private` and `images` are already set in
the [author workflow](publication.md#author-workflow).

```bash
umask 077
private="$HOME/kneeoa-private"
mkdir -p "$private"
images="$private/hirescam.local.json"
if [[ ! -e "$images" ]]; then
  cp -n docs/hirescam.example.json "$images"
fi
```

Set these paths relative to the JSON file or use absolute paths.
The optional `selection` file is needed only for the original figures
and historical report.

| Key | Required input |
| --- | --- |
| `dicom` | 902 baseline bilateral radiographs named `<participant>.dcm`. |
| `points` | One 74-landmark file per test knee named `<participant>_L.pts` or `<participant>_R.pts`. The independent workflow creates these from bilateral files during `prepare-cam`. |
| `h5` | OAI HDF5 file with grades, patch order and reference pixels. |
| `splits` | Restored directory containing `splits.json` and `cv_folds.json`. |
| `ours` | Parent of the archived `kl/` and `kl_oarsi/` directories, including the original training and prediction records. |
| `scheme` | Tiulpin 2018 `scheme_c` directory with five folds, three seeds per fold and ensemble results. |

Choose an output directory separate from all inputs. Use `cpu`, `cuda`
or `mps` for Quantus. The original study used `mps`.

```bash
cam_out="$private/hirescam"
device=cpu
(
  set -eu
  for stage in prepare hirescam anatomy quantus
  do
    bash command_explainability.sh "$stage" --config "$images" --out "$cam_out" --device "$device"
  done
)
```

Set `hirescam` in the [numerical configuration](numerics.md#requirements-and-inputs)
to the full path of `$cam_out`. The `all`, `figures` and `report` actions
of `command_explainability.sh` produce the [historical report and figures](../archive/v1.0.0/docs/hirescam.md)
and require the original nine-case selection.

</details>
