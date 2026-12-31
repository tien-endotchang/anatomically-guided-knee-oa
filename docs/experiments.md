# Grading experiments and evaluation

This guide covers the KL and OARSI comparisons in Tables II–III, S3 and S6
and the confusion matrices in Figures 5–6, S1 and S2. See the
[manuscript guide](../README.md#results-and-manuscript-guide) for the other experiments.

## Classification

### Single models and ensembles

Table II reports KL grading for **14 configurations** on OAI and MOST.
Each fold includes nine single models and five ensembles. Joint models
predict KL and six OARSI grades.

| Method | Single models | Ensembles within each fold |
| --- | --- | --- |
| [HCGN](hcgn.md) | KL-only | — |
| [AntonyCNN](densenet_drs.md) | KL-only | — |
| [DenseNet121](densenet_drs.md) | KL-only | DenseNet121-DRS |
| [Tiulpin 2018](tiulpin2018.md) | KL-only | Three-seed ensemble |
| [Tiulpin 2020](tiulpin2020.md) | KL-only, joint A and joint B | Joint A+B |
| [Our models](p0.md) | KL-only and joint | One [three-seed ensemble](p0.md#three-seed-ensemble) per task setting |

For DenseNet121-DRS, Tiulpin 2018 and our models, we summed the logits of
three networks trained with seeds 21, 42 and 84 in the same fold. The
corresponding single models used seed 42. For Tiulpin 2020, we averaged
the logits of SE-ResNet-50 (A) and SE-ResNeXt-50 (B) for joint grading.
We scored each ensemble within its fold before averaging metrics across folds.

Figure 5 shows the OAI KL confusion matrices for eight single models.
Figure S2 shows Tiulpin 2020 B on OAI. Figure S1 covers all 14 configurations
on MOST. The [attribution analysis](hirescam.md) compares our two single
models with the Tiulpin 2018 ensemble.

### OARSI grading

We compared **five joint configurations** on both cohorts. The single
models were Tiulpin 2020 A, Tiulpin 2020 B and our joint model. The ensembles
were A+B and our three-seed joint ensemble.

Table III reports quadratic weighted kappa (QWK) for each feature. Table S6
reports accuracy and weighted F1. Table S3 compares overall accuracy with
always predicting grade 0. Figure 6 shows the six OAI confusion matrices
for our single joint model.

## Evaluation metrics

All five folds used the same test knees in each cohort. For each OARSI
feature, we retained grade 0 and excluded missing or invalid grades.
All five joint configurations were scored on the same knees for that feature.

- **Grading scores.** We calculated overall accuracy, weighted F1 and QWK
  separately in each fold, then reported the arithmetic mean and population
  standard deviation (`ddof=0`) across folds. The [scoring code](../src/kneeoa/evaluation/classification.py)
  weights each grade's F1 by its reference count (`zero_division=0`) and
  uses Cohen's kappa with `weights="quadratic"`.
- **Confusion matrices.** For Figures 5–6, S1 and S2, we pooled prediction
  counts across folds and divided each row by the total count for that
  reference grade. Diagonal entries give recall for each grade.

## Recompute metrics from saved predictions

For the **complete comparison**, follow the [independent study workflow](reproduction.md).
It covers all 14 KL and five joint configurations. Its `most-t20` and `most-ours`
stages verify the [joint outputs saved during MOST evaluation](most-oarsi.md).
The [publication workflow](publication.md) builds manuscript tables and
figures from retained study results.

### Individual model checks

The [classification script](../scripts/evaluation/classification.sh) scores
saved predictions without loading weights. It handles **KL on both cohorts
and OARSI on OAI**. The standard MOST files contain KL only.
Use the full workflow to score the separate seven-head outputs.

After [training and evaluating our models on OAI](../README.md#train-and-evaluate),
keep `out` set to the same run directory. From the repository root, activate
the [evaluation environment](environments.md#environments-by-task) with the packages in
[requirements/evaluation.txt](../requirements/evaluation.txt), including
Matplotlib for the OAI plots. Choose a fresh private report directory each time.

```bash
(
  set -e
  out="${out:-$HOME/kneeoa-private/primary-01}"
  reports="$HOME/kneeoa-private/grading-check-01"
  export PY="$(command -v python)"
  for task in kl kl_oarsi; do
    bash scripts/evaluation/classification.sh \
      --runs "$out/P0_${task}_s42/attempt_01" \
      --models "ours/$task" --datasets oai --check \
      --out "$reports/$task"
  done
)
```

The two training runs have separate directories, so the loop checks each
one separately. After [MOST inference](../README.md#most-kl-grading), omit
`--datasets oai` to check both cohorts or use `--datasets most` for MOST alone.
Change `reports` before rerunning. Each `--out` directory must be new.

The evaluator expects five [prediction files](output_format.md#check-one-fold) under
`<runs>/<model>/<dataset>/`. It checks the knee IDs, reference grades,
probabilities and predicted grades. If `metrics.json` is present, it also
checks the recorded dataset, task and OAI split digest.

With `--check`, the evaluator requires `metrics.json` and compares the
recomputed fold scores, counts and summaries with the saved values.
For each model and cohort, expect `max_absolute_error` of at most `1e-12`.
When checking both cohorts, any recorded checkpoint lists must agree.
These checks establish consistency with the saved results. Verifying which
participants entered training also requires the [training records](training-revisions.md).

<details>
<summary>Which configurations does the script accept?</summary>

Without `--models`, the script expects eight paths under one `--runs` directory.
A missing model or fold stops the run. Use `--models` to select the paths
available in your [baseline runs](baselines.md#optional-checks-of-saved-predictions) or [primary runs](#individual-model-checks).

| Default model path | Predictions |
| --- | --- |
| `hcgn/kl` | HCGN |
| `densenet_drs/antonycnn/kl` | AntonyCNN |
| `densenet_drs/densenet121_drs/kl` | DenseNet121-DRS ensemble |
| `tiulpin2018/kl` | Single model or ensemble, depending on the runs directory |
| `tiulpin2020/kl` | Tiulpin 2020 KL-only |
| `tiulpin2020/kl_oarsi` | Tiulpin 2020 A+B |
| `ours/kl` | Our KL-only model |
| `ours/kl_oarsi` | Our joint model |

Select the single DenseNet121 explicitly with `--models densenet_drs/densenet121/kl`.
For Tiulpin 2018, run the check separately with `--runs` pointing to
`scheme_c/results/single` and `scheme_c/results/ensemble`. Use the complete
workflow for the individual Tiulpin 2020 joint models and our three-seed ensembles.

</details>

### Output files

Each successful check prints the report directory. The files cover only
the selected predictions.

| File | Contents |
| --- | --- |
| `results.json` | Fold scores and summaries on their original scale, plus verification results with `--check` |
| `table_ii.csv` | KL metrics for each selected cohort and configuration |
| `table_iii.csv` | OARSI metrics by feature when evaluating joint models on OAI |
| `figure_4.png` | OAI KL confusion matrices for the selected models, using the original diagnostic filename |

In both CSV files, `n` counts eligible knees per fold. Accuracy and weighted
F1 are percentages, and `qwk_pct` is QWK multiplied by 100. The same scaling
applies to their standard deviations.
For parameter counts, input sizes and the [printed figure numbering](publication.md#figure-numbering-and-private-materials),
see the publication workflow.

## Cohorts

All models used the same five participant-level folds for the 7,150 OAI
development knees. The held-out OAI test set contained 1,794 knees from
902 participants. See the [input guide](inputs.md) for reference grade
selection and [cohort verification](inputs.md#5-verify-both-cohorts).

### MOST external evaluation

We evaluated all 14 configurations on 5,376 MOST knees from 2,731 participants
without fine-tuning. We also [reweighted MOST](numerics.md#most-grade-reweighting)
to match the OAI test KL grade distribution and examined the change in QWK.

The left and right landmark ranges overlapped horizontally in 24 of 2,734
participants before KL exclusions. We did not visually review these cases
and retained all 30 knees with valid KL grades in the primary analysis.
A [sensitivity analysis](numerics.md#most-landmark-overlap) omitted 30 knees
for KL and 28 per OARSI feature. The largest absolute changes in five-fold
mean QWK (×100) were 0.06 points for KL and 0.41 points for OARSI grading.

### Landmark quality control

We reviewed flagged OAI radiographs and excluded nine of 8,953 KL-graded
knees. One yielded only 33 of 41 patches. Four had landmarks on the opposite
knee. In two other participants, the landmark order was reversed and both
knees were mislocalized. We retained the opposite knee whenever eligible.

All nine exclusions were in the development set. The held-out test set and
the remaining fold assignments were unchanged. The [split index](../manifests/oai/split_index.csv)
records the nine exclusions. Keep all 8,953 knees in the source HDF5 file.
[Restoring the split](inputs.md#3-restore-the-oai-split) applies the exclusions
automatically.
