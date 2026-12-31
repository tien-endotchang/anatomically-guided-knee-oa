# Statistical analysis and numerical results

Use this guide to check the estimates, confidence intervals and sensitivity
analyses in the manuscript and supplement. These commands read saved
predictions, heatmaps and perturbation scores. They do not train models or
repeat inference.

- For individual models, use the [grading checks](experiments.md#individual-model-checks).
- To train and evaluate all models, follow the [independent study workflow](reproduction.md).
- To turn completed results into tables and figures, use the [publication guide](publication.md).

## Requirements and inputs

Run from the repository root in Bash with the [publication environment](publication.md#check-the-software-without-study-data).
Keep all inputs, results and logs outside the repository. Use the same
OAI split for training and analysis.

For an independent run, set `out` to the study directory from
`command_reproduce.sh`. It already contains `inputs.json` with the paths
and training records for that run. Keep its `refit` field.

```bash
umask 077
out="$HOME/kneeoa-private/run-01"
config="$out/inputs.json"
numbers="$out/numbers"
export KNEEOA_SPLIT_DIR="$out/splits"
```

For the authors' archived runs, use the [original study configuration](publication.md#author-workflow)
instead. Its `config` points to a private copy of the [numerical example](numerics.example.json).
Relative paths resolve from the JSON file's directory. All commands below
use `numbers` for the directory containing the eight stages.

## Recompute the numerical results

If `numbers/` is complete, [verify it](#verify-existing-results) directly.
To recompute all eight stages, choose a new directory outside the inputs.
The example keeps the existing results intact.

```bash
numbers="$(dirname "$config")/numbers-replay-01"
bash command_publication.sh numbers --config "$config" --numbers "$numbers"
```

Expect `Verified all numerical stages`. The command runs the stages in the
order below and checks that they used consistent inputs. Keep the same shell
for the remaining commands. Each stage writes one directory and records
the inputs, settings and CSV checksums in `manifest.json`.

## Verify existing results

```bash
PYTHONPATH=src python -m kneeoa.numerics verify --complete --out "$numbers"
```

Expect eight lines starting with `Verified`. This checks that all stages
are present and that their CSV files match the recorded checksums. It
does not compare new predictions with the original study results.

<details>
<summary>Repeat one stage or compare the original results</summary>

For one stage, pass its name to `python -m kneeoa.numerics` with the same
`--config` and `--out` arguments. Use `PYTHONPATH=src`. The stage directory
must be new. For example, `cohort` needs the completed `oarsi` stage under
the same output root. Keep incomplete outputs separate before retrying.

For the authors' original runs, add `--reference "$reference"` to the
verification command, with `reference` set to the private directory of
30 aggregate CSVs. The [reference check](../src/kneeoa/numerics/reference.py)
compares labels and counts and uses an absolute tolerance of `1e-10` for
numeric values. The reference files supply no calculated values.

</details>

## Numerical stages and output files

Paths below are relative to `$numbers/<stage>/`. Grading scores use the
manuscript's ×100 scale. Correlations and Quantus metrics retain their
original scale.

| Stage | Results and files to inspect |
| --- | --- |
| [kl](../src/kneeoa/numerics/kl.py) | `kl_classification.csv` contains Table II. `kl_error_by_fold.csv` gives 140 scores per metric (14 configurations × 2 cohorts × 5 folds). See `kl_paired.csv` for paired differences and `kl_confusion.csv` for pooled counts. |
| [oarsi](../src/kneeoa/numerics/oarsi.py) | `oarsi_classification.csv` contains accuracy, weighted F1 and QWK for six features, five joint configurations and two cohorts (Tables III and S6). `oarsi_confusion.csv` supplies Figure 6. |
| [cohort](../src/kneeoa/numerics/cohort.py) | `cohort_distribution.csv` gives grade counts (Table I). `split_summary.csv` reports fold sizes and participant overlap (Table S1). `constant_predictors.csv` compares accuracy with always predicting grade 0 and the most frequent grade on the same eligible knees (Table S3). |
| [loss](../src/kneeoa/numerics/loss.py) | `loss_validation.csv` reports validation metrics at the selected checkpoints for 15 networks trained separately from the main comparison. `loss_summary.csv` compares the three OARSI weights (0.2, 0.5 and 1.0) across five folds (Table S2). |
| [grid](../src/kneeoa/numerics/grid.py) | `grid_comparison.csv` gives anatomical minus Grid41 differences for KL and each OARSI feature. `grid_contrasts.csv` includes the mean difference across the six equally weighted features (Tables VI and S7). |
| [coverage](../src/kneeoa/numerics/coverage.py) | `coverage_rho.csv` and `coverage_paired.csv` give compartment-level and region-level correlations and paired differences under native and common coverage. Select `group=2-4` for Tables IV and S4. |
| [quantus](../src/kneeoa/numerics/quantus.py) | `quantus_summary.csv`, `quantus_folds.csv` and `quantus_contrasts.csv` report the four attribution metrics. Select `group=all` for Table V and `all` or `2-4` for Table S5. |
| [geometry](../src/kneeoa/numerics/geometry.py) | `patch_geometry.csv` gives patch width in millimeters and the fraction of each knee's covered area appearing in multiple patches (supplement pp. 1–2). |

<details>
<summary>Inputs for the eight stages</summary>

- **KL and OARSI.** Supply the five-fold prediction archives for both
  cohorts, including the individual networks and [ensembles](experiments.md#classification).
  The [original study](most-oarsi.md#predictions-used-in-the-manuscript)
  obtained the six feature predictions in a second evaluation. New runs
  save all heads together. Use the generated `inputs.json` with the
  verified [scoring files](most-oarsi.md#prepare-the-scoring-files).
  Keep the initial exports, MOST label CSV, ROI cache and training records.
  For new runs, `most_seeds` and `most_oarsi.ours` point to the same directory.
  The archived example allows a separate directory for the seed logits.
- **Cohorts.** Supply both [HDF5 files and the restored OAI split](inputs.md).
  The stage checks participant separation in every fold. OARSI scoring
  retains grade 0 and excludes missing and invalid grades by feature.
- **Loss and placement.** Use the [loss-weight runs](training-revisions.md#loss-weight-sensitivity)
  and [Grid41 runs](grid41.md#compare-the-two-placements) alongside the seed-42 anatomical models from
  the same study run. The loss stage checks normalization and class weights
  against the primary joint model.
- **Attribution and geometry.** Point `hirescam` to the completed
  [HiResCAM workflow](hirescam.md#run-the-pipeline), including unperturbed
  predictions, heatmaps, anatomical measurements and Quantus scores.
  These calculations do not require the nine cases selected for Figure 7.

</details>

## Paired bootstrap confidence intervals

We resampled test participants with replacement 10,000 times within each
cohort. Each participant contributed all eligible knees and the corresponding
predictions from every model and fold. The 2.5th and 97.5th percentiles of
the paired differences gave pointwise 95% confidence intervals conditional
on the trained models (Section II-J).

| Stage | Bootstrap seed | Calculation within each resample |
| --- | ---: | --- |
| KL | 20261216 | Recompute QWK for each model and fold and average the five paired differences. |
| Grid41 | 20261216 | Use shared participant draws across features to estimate the interval for the mean OARSI QWK difference. |
| Coverage | 20261225 | Use the five-fold mean heatmap for each knee. Recalculate Spearman correlations with reranking and midranks for ties. |
| Quantus | 20261217 | For each metric and fold, keep knees with valid scores for all three models. Give all five folds equal weight. |

In `quantus_validity.csv`, the `per_fit` rows use indices 0–4 for folds 1–5.
The `fold` column in `quantus_folds.csv` and `quantus_targets.csv` uses 1–5.
The latter checks perturbation targets against unperturbed attribution
predictions. The comparison on supplement p. 4 instead uses archived grading
predictions as the reference. Three of 8,970 Tiulpin 2018 predictions differed
in that comparison.

## MOST grade reweighting

Our joint model had higher KL QWK on MOST despite lower accuracy. To examine
the role of the grade distribution, we reweighted MOST for our KL-only and
joint models and their three-seed ensembles (supplement p. 3).

Within each fold, we multiplied each reference-grade row of the MOST
confusion matrix by the OAI test proportion divided by the MOST proportion
for that grade. This retained all knees and preserved recall for each grade.
We recomputed accuracy and QWK using the weighted counts, including both
marginal distributions for QWK, then averaged the five fold estimates.

The `kl` stage writes the counts, weights, fold scores and means to
`kl_confusion_by_fit.csv`, `kl_grade_weights.csv`, `kl_by_fit.csv` and
`kl_summary.csv`. Our single joint model's KL QWK changed from 82.67 to
78.70. Table II and Figure S1 use the observed grade distributions.

## MOST landmark overlap

We retained knees from participants whose left and right landmark ranges
overlapped horizontally because we had no visual confirmation of mislocalization.
To assess the effect of possible errors, we repeated scoring without these
knees (supplement p. 1). This check concerns landmarks on opposite knees.
The `geometry` stage measures overlap between patches on the same knee.

Use the same `config`, restored split and completed `kl` and `oarsi` results
as above. Use the [bilateral point files](inputs.md#4-external-evaluation-on-most)
for all preprocessed participants, including those without valid KL grades.
This check needs no DICOMs or new inference.

The example uses `MOST_POINTS` from the [baseline setup](baselines.md#set-the-image-and-landmark-paths)
first, then the older `MOST_ROOT` layout. With neither set, it uses
`$most/points`, which defaults to `$HOME/kneeoa-private/licensed/most/points`.
If you use a custom layout, set `MOST_POINTS` again in each new shell.
Choose a fresh output directory outside `$numbers`.

```bash
(
  set -eu
  private="${private:-$HOME/kneeoa-private}"
  if [[ -n "${MOST_POINTS:-}" ]]; then
    points="$MOST_POINTS"
  elif [[ -n "${MOST_ROOT:-}" ]]; then
    points="$MOST_ROOT/preprocess_Points_Knee_Radiographs"
  else
    points="${most:-$private/licensed/most}/points"
  fi
  sensitivity="$private/most-sensitivity-01"
  PYTHONPATH=src python -m kneeoa.numerics.most_overlap \
    --config "$config" --numbers "$numbers" --points "$points" --out "$sensitivity"
  PYTHONPATH=src python -m kneeoa.numerics verify --out "$sensitivity"
)
```

The [analysis](../src/kneeoa/numerics/most_overlap.py) screens both sets of
74 landmarks before KL filtering. It checks prediction files, knee counts
and unrounded primary QWKs, then applies the same exclusions to every model
and fold for each feature. In `most_overlap/most_overlap.csv`, `delta` is
the restricted five-fold mean QWK minus the original mean before rounding.

In the study, 24 of 2,734 participants had overlapping landmark ranges.
The file contains 44 comparisons, separate from the 30 primary CSVs.

| Endpoint | Comparisons | Omitted knees per comparison | Largest absolute QWK change (points) |
| --- | ---: | ---: | ---: |
| KL | 14 | 30 | 0.06 |
| Six OARSI features | 30 | 28 | 0.41 |

Our single joint model's KL QWK changed from 82.67 to 82.63. New fits can
yield different results.
