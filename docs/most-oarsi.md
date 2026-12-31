# OARSI grading on MOST

For each joint model, the [independent workflow](reproduction.md) saves
all seven heads during the first evaluation of each MOST knee. The KL and
six OARSI predictions come from the same forward pass without fine-tuning.
The [original study](#predictions-used-in-the-manuscript) obtained the
OARSI predictions later using the same trained checkpoints.

We compared our single joint model and joint ensemble with
[Tiulpin 2020](tiulpin2020.md) A, B and A+B. For each feature, all five
configurations used the same knees with valid reference grades.

## Prepare the scoring files

Run `most-t20` after checking the baselines and `most-ours` after running
`p0` and `ensemble`, as shown in [step 4](reproduction.md#4-run-the-remaining-experiments).
Keep the [original member files](output_format.md#ensemble-and-most-prediction-files),
checkpoints, normalization records and MOST ROI cache together.
A baseline run that saved only KL lacks the required logits. Use a fresh
study directory and the current launchers for new runs.

The two stages verify the saved outputs, check a subset against the trained
models and write the following files. Each directory contains a `run.json`
record after all five folds pass. The paths are recorded in `inputs.json`.

| Directory under the run root | Member logits in fold F (1–5) | Prediction file in that directory |
| --- | --- | --- |
| `most-ours/` | `s21_F.npz`, `s42_F.npz`, `s84_F.npz` | `test_pred_foldF.npz` for our seed-42 joint model |
| `most-t20/` | `joint_a_F.npz`, `joint_b_F.npz` | `test_pred_foldF.npz` for A+B |

Each member file stores knee IDs and logits for all seven heads.
The [scoring code](../src/kneeoa/numerics/oarsi.py) checks the seed-42
and A+B predictions against the member logits. Within each fold, it sums
logits across our three seeds and averages logits for A+B.

The `numbers` stage reports the five-fold mean and population SD of accuracy,
weighted F1 and QWK for both cohorts in
`numbers/oarsi/oarsi_classification.csv` under the run directory.

## Reference grades

The [MOST preprocessing pipeline](inputs.md#4-external-evaluation-on-most)
matches baseline grades by `MOSTID` and knee side. JSL and JSM correspond
to JSNL and JSNM. Fractional JSN grades are rounded to the nearest integer,
with halves rounded up.

The exporter verifies the reference grades before treating codes 8 and 9
as missing (`-999`). We retain grade 0 and exclude missing grades separately
for each feature. This gives 5,007 eligible knees per feature except
OSFL (5,005) and OSFM (5,006).

## Inference checks

For every fold, the [exporter](../src/kneeoa/evaluation/most_export.py)
checks the source files, checkpoints, normalization, knee order and labels.
It recomputes KL probabilities for all 5,376 knees from each member's
stored logits and checks the standard KL files for all five members and
both ensembles. This checks storage and aggregation.

For an independent check, the exporter reloads each checkpoint and runs
the same 17 knees per fold at batch sizes 16 and 1. The subset covers
both sides and the observed grades. It compares all seven heads against
the saved predictions and checks agreement between batch sizes.
The MIL checks use the [device recorded during grading](p0.md#grading-device-and-verification).
Tiulpin 2020 uses CUDA. For CUDA checks, select one visible GPU of the
same model and use the same PyTorch and CUDA versions as during inference.
Every comparison requires unchanged predicted grades and a maximum
absolute probability difference of `1e-5` or less.

For a full checkpoint check, add `--verify-full` when first running
`most-t20`, `most-ours` or `all`. This also checks all 5,376 knees
per fold at the original batch size (16 for MIL, 32 for Tiulpin 2020).
Only the first evaluation supplies predictions for scoring.

If a check fails, inspect the error and the private `most-ours-failure.log`
or `most-tiulpin2020-failure.log` when present. Compare inputs, folds,
device, software versions and normalization against the original export.
A failed check leaves no completed scoring directory.

## Predictions used in the manuscript

The original MOST evaluation saved only KL predictions. We repeated
inference with the same OAI-trained checkpoints to obtain OARSI grades.
The following device comparisons describe that study.

| MOST results | Source of predictions |
| --- | --- |
| KL, all models (Table II and Figure S1) | [Original MOST evaluation](../src/kneeoa/numerics/kl.py) |
| OARSI, our joint models (Tables III, S3 and S6) | Additional CPU inference |
| OARSI, Tiulpin 2020 A, B and A+B (Tables III, S3 and S6) | Additional inference on Apple MPS |

For Tiulpin 2020, we used the same ten checkpoints, knee crops and
fold-specific normalization as in the original CUDA evaluation.

### KL predictions across devices

We compared the KL predictions from the MPS run with the original CUDA
predictions. For A+B, the maximum absolute difference in KL class
probabilities exceeded `1e-5` in each fold. We therefore checked how
often predicted grades differed and how much the five-fold mean QWK changed.

| Tiulpin 2020 configuration | KL predictions that differed | Total predictions |
| --- | ---: | ---: |
| A | 1 | 26,880 |
| B | 4 | 26,880 |
| A+B | 3 | 26,880 |

All five folds used the same 5,376 knees. For each configuration, fewer
than 0.02% of predicted KL grades differed and the absolute difference in
five-fold mean KL QWK was below 0.003 points on the manuscript's ×100
scale. We retained the original CUDA predictions for these three
configurations in Table II and Figure S1.

### CPU verification of OARSI predictions

The original CUDA files contained no OARSI predictions for direct
comparison. We therefore repeated inference on CPU for 347 knee–fold
pairs to check the stability of the Tiulpin 2020 A+B predictions on MPS.

We started with a fixed subset covering left and right knees and different
grades. We included all three A+B disagreements in KL grade between MPS and
CUDA. Because small numerical differences can change the predicted grade
when two classes have similar probabilities, we also included every case
where the two highest MPS probabilities differed by at most 0.002 for KL
or an OARSI feature with a valid reference grade.

CPU and MPS agreed on all 2,034 OARSI predictions with valid reference
grades, including 205 with a probability gap of at most 0.002. The maximum
absolute difference in class probabilities was below `3e-6`. This check
covered only the selected A+B predictions.

The [numerical workflow](numerics.md) computes the manuscript metrics
from saved predictions and member logits. The authors' original prediction
files are private.

<details>
<summary>Optional checks with the authors' original checkpoints</summary>

For independently trained models, use the [study workflow](reproduction.md).
The commands below require the original study checkpoints, prediction
files and input records.

Both commands test whether CPU inference reproduces the original KL
predictions within the strict tolerance above. The Tiulpin 2020 check can
stop if the probabilities differ from the archived CUDA values by more
than `1e-5`, even when all predicted grades agree. Use only completed
exports with a `run.json` file for scoring.

From the repository root, activate the [publication environment](environments.md#reactivate-an-environment)
and set `KNEEOA_SPLIT_DIR` to the restored OAI split directory. Define the
following private paths before running either command.

| Variable | Input |
| --- | --- |
| `H5`, `CSV` | MOST baseline patch HDF5 and label CSV |
| `P0` | Joint seed-42 directory containing `train/` and `most/` |
| `SEEDS` | Training root containing both additional joint runs and their results |
| `TI` | Tiulpin 2020 directory containing `joint_a/`, `joint_b/` and `kl_oarsi/` |
| `CACHE` | Corresponding `inputs/most` directory with ROI images and manifest |
| `OUT` | Fresh private output directory |

```bash
export PYTHONPATH="$PWD/src"
python -m kneeoa.evaluation.most_oarsi ours --root "$P0" --h5 "$H5" \
  --labels "$CSV" --extra-seeds "$SEEDS" --out "$OUT/ours"
python -m kneeoa.evaluation.most_oarsi tiulpin2020 --root "$TI" --cache "$CACHE" \
  --h5 "$H5" --labels "$CSV" --out "$OUT/tiulpin2020"
```

If both exports pass, edit a private copy of the
[numerical configuration](numerics.example.json). Use the full path to
`$OUT/ours` for both `most_oarsi.ours` and `most_seeds`, and the full path
to `$OUT/tiulpin2020` for `most_oarsi.tiulpin2020`. Run the
[numerical stages](numerics.md) to score all five configurations.

**Additional MIL check.** For the original CPU run, append
`--paper-members` and the directory containing all 15 reference member
files to the `ours` command. This mode requires exact agreement in knee
IDs and logits for all seven heads of every member. For seeds 21 and 84
it records KL probability differences from the earlier export, including
any tolerance failures, and rejects any change in predicted grade.
This option is unavailable for independent runs.

</details>
