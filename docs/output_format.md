# Grading predictions and evaluation metrics

Use this guide after inference to [inspect one prediction file](#inspect-a-prediction-file),
[check saved scores](#verify-saved-metrics) or [find a manuscript result](#from-predictions-to-manuscript-results).
Keep per-knee predictions, logits, checkpoints and training records private.

## Locate the task directories

The [full study workflow](reproduction.md#1-configure-the-study) reads
`experiment.json` and records the task directories in `$out/inputs.json`.
The rows below follow Table II. The first nine are single models and the
last five are ensembles, with the number of networks in parentheses.

- `$base` stands for `$KNEEOA_RUNS` in the [baseline guides](baselines.md#connect-the-outputs-to-the-study).
  `$scheme` is `$base/t18/runs/scheme_c` and `$t20` is `$base/t20/runs/tiulpin2020`.
- `$p0` is `$out/p0` in the full study. For a [standalone run](p0.md#find-the-results),
  it is the directory passed to `ours_p0.sh --out`.
- For an [individual check](experiments.md#individual-model-checks), pass
  the directory preceding the `--models` suffix as `--runs`. The script
  accepts 10 configurations. For the four marked with a dash, use the
  [full numerical workflow](numerics.md#numerical-stages-and-output-files).

| Table II model | Task directory | Study key | `--models` |
| --- | --- | --- | --- |
| HCGN | `$base/hcgn/kl` | `hcgn/kl` | `hcgn/kl` |
| AntonyCNN | `$base/densenet_drs/antonycnn/kl` | `densenet_drs/antonycnn/kl` | `densenet_drs/antonycnn/kl` |
| DenseNet121 | `$base/densenet_drs/densenet121/kl` | `dense_single` | `densenet_drs/densenet121/kl` |
| Tiulpin 2018 | `$scheme/results/single/tiulpin2018/kl` | `t18_single` | `tiulpin2018/kl` |
| Tiulpin 2020 KL | `$t20/kl` | `tiulpin2020/kl` | `tiulpin2020/kl` |
| Ours KL | `$p0/P0_kl_s42/attempt_01/ours/kl` | `ours/kl` | `ours/kl` |
| Tiulpin 2020 A | `$t20/joint_a` | `joint_a` | — |
| Tiulpin 2020 B | `$t20/joint_b` | `joint_b` | — |
| Ours Joint | `$p0/P0_kl_oarsi_s42/attempt_01/ours/kl_oarsi` | `ours/kl_oarsi` | `ours/kl_oarsi` |
| DenseNet121-DRS (3) | `$base/densenet_drs/densenet121_drs/kl` | `densenet_drs/densenet121_drs/kl` | `densenet_drs/densenet121_drs/kl` |
| Tiulpin 2018 (3) | `$scheme/results/ensemble/tiulpin2018/kl` | `tiulpin2018/kl` | `tiulpin2018/kl` |
| Ours KL (3) | `$out/ensemble/results/ensemble/ours/kl` | `kl_ensemble` | — |
| Tiulpin 2020 A+B (2) | `$t20/kl_oarsi` | `tiulpin2020/kl_oarsi` | `tiulpin2020/kl_oarsi` |
| Ours Joint (3) | `$out/ensemble/results/ensemble/ours/kl_oarsi` | `kl_oarsi_ensemble` | — |

For example, both [Tiulpin 2018](tiulpin2018.md#outputs-and-verification)
checks use `--models tiulpin2018/kl`. Set `--runs` to `$scheme/results/single`
or `$scheme/results/ensemble`. The ensemble includes the same seed-42
checkpoint as the single model. For Tiulpin 2020 KL and A+B, use
`--runs "$base/t20/runs"`.

Twelve study keys appear under `models` in `inputs.json`. The
[archive reader](../src/kneeoa/numerics/archives.py) derives `kl_ensemble`
and `kl_oarsi_ensemble` from `ours_ensemble` (`$out/ensemble/results`).
The [archived study example](numerics.example.json) uses the same keys with
different paths. [Grid41](grid41.md#read-the-grid41-results) uses our two
seed-42 paths with `$out/grid` in place of `$p0` and has OAI results only.

## Check one fold

Each Table II task directory contains `oai/` and `most/`. Each cohort
directory has `metrics.json` and five files named `test_pred_fold1.npz`
through `test_pred_fold5.npz`. Fold F identifies the OAI validation fold
used during training. Each file covers the **same full test cohort** of
1,794 OAI knees (902 participants) or 5,376 MOST knees (2,731 participants).

### Knee identifiers and grading heads

The [classification reader](../src/kneeoa/evaluation/predictions.py)
expects exactly one `ids` array and three arrays per head in a standard
file. N counts all test knees and C counts the possible grades. Every
file includes KL. Joint models also include six OARSI heads on OAI.
On MOST, those heads are in [separate files](#ensemble-and-most-prediction-files).

| Array | Shape | Definition |
| --- | --- | --- |
| `ids` | `(N,)` | Unique Unicode HDF5 knee IDs. Preserve leading zeros and the side suffix (`_L` or `_R`). |
| `true_<head>` | `(N,)` | Integer reference grades. `-999` denotes a missing or invalid grade. |
| `prob_<head>` | `(N, C)` | Finite floating-point probabilities in [0, 1]. Column j gives the probability of grade j. Each row sums to one within `1e-5`. |
| `pred_<head>` | `(N,)` | Integer predicted grades from `prob_<head>.argmax(axis=1)`. Ties select the lowest grade. |

Use the head name to look up each array. The [shared targets](../src/kneeoa/evaluation/cohorts.py)
and [Tiulpin 2020 outputs](tiulpin2020.md#grading-heads-and-missing-labels)
use different orders. The six OARSI rows below follow Table III.

| Head | Reference grade | Grades | OAI knees scored | MOST knees scored |
| --- | --- | --- | ---: | ---: |
| `kl` | Kellgren–Lawrence grade | 0–4 | 1,794 | 5,376 |
| `jsnl` | Lateral joint space narrowing | 0–3 | 1,794 | 5,007 |
| `jsnm` | Medial joint space narrowing | 0–3 | 1,794 | 5,007 |
| `ostl` | Lateral tibial osteophytes | 0–3 | 1,134 | 5,007 |
| `osfl` | Lateral femoral osteophytes | 0–3 | 1,134 | 5,005 |
| `ostm` | Medial tibial osteophytes | 0–3 | 1,134 | 5,007 |
| `osfm` | Medial femoral osteophytes | 0–3 | 1,134 | 5,006 |

### Reference grades and missing values

Keep every prediction row. For each head, score only rows where
`true_<head> != -999`. Grade 0 is valid. For example, the 660 OAI test knees
without osteophyte grades still contribute to KL and joint space narrowing
(Table I). The [MOST feature exporter](most-oarsi.md#reference-grades)
maps codes 8 and 9 to `-999` after checking the source grades.

The reader checks sorted knee ID and reference grade pairs against the
[cohort digests](../manifests/cohorts.json). Keep rows aligned by knee ID
when combining predictions across models.

### Inspect a prediction file

After evaluating our joint model on OAI, keep `out` set to the run directory
from the [README](../README.md#train-and-evaluate) or the full study.
Run this example in Bash with Python 3 and NumPy. It prints only aggregates.

```bash
p0="${out:?Set out to your run directory}"
if [[ -d "$p0/p0" ]]; then p0="$p0/p0"; fi
python3 - "$p0" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

p0 = Path(sys.argv[1])
directory = p0 / "P0_kl_oarsi_s42/attempt_01/ours/kl_oarsi/oai"
with np.load(directory / "test_pred_fold1.npz", allow_pickle=False) as data:
    print("Test knees", len(data["ids"]))
    for head in ("kl", "jsnl", "osfm"):
        prob = data["prob_" + head]
        assert np.array_equal(data["pred_" + head], prob.argmax(axis=1))
        print(head, prob.shape, "scored", int((data["true_" + head] != -999).sum()))

summary = json.loads((directory / "metrics.json").read_text())["summary"]
kl = summary["kl"]["kappa"]
features = ("jsnl", "jsnm", "ostl", "osfl", "ostm", "osfm")
mean_qwk = np.mean([summary[h]["kappa"]["mean"] for h in features])
print(f"KL QWK (five folds) {100 * kl['mean']:.2f} ± {100 * kl['std']:.2f}")
print(f"Mean OARSI QWK (five folds) {100 * mean_qwk:.2f}")
PY
```

Expect 1,794 rows for all three heads. KL has five probability columns.
JSNL and OSFM each have four. The scored counts are 1,794, 1,794 and 1,134.
The last two lines read the five-fold summary. The study values were
**79.87 ± 0.24** for KL (Table II) and **69.11** for the equally weighted
mean of the six OARSI QWKs (Table VI, panel C). New fits can differ.

## Ensemble and MOST prediction files

The standard MOST files give KL predictions for Table II and Figure S1.
During that evaluation, each joint member saves its raw logits separately.
Use [the verified exports](most-oarsi.md#prepare-the-scoring-files) for
Tables III, S3 and S6. F identifies the fold (1–5).

| Files | Contents per fold |
| --- | --- |
| Standard `test_pred_foldF.npz` | 4 arrays for KL alone or 22 for joint grading on OAI. |
| `mil_logits/foldF.npz` under each P0 OAI evaluation and the KL-only MOST evaluation | `ids` and raw logits keyed by head name. KL has five columns. Each of the six OAI joint feature heads has four. `metrics.json` links each file to its checkpoint, normalization and standard predictions. |
| [Our three-seed runs](p0.md#three-seed-ensemble) under `$out/ensemble/results/{seed21,seed42,seed84,ensemble}/ours/<task>/<dataset>/` | Standard arrays plus `logits_<head>` of shape `(N, C)` for each head, giving 5 or 29 arrays. |
| `most/joint_logits/foldF.npz` in the P0 joint task, the seed-21 and seed-84 joint tasks, and Tiulpin A and B | `ids` and seven raw logit arrays. KL has shape `(5376, 5)` and each OARSI feature has shape `(5376, 4)`. `manifest.json` links folds to checkpoints, normalization, inputs, devices and KL files. |
| `$out/most-ours/test_pred_foldF.npz` and `$out/most-t20/test_pred_foldF.npz` | 22 arrays for all seven heads from our seed-42 joint model and Tiulpin 2020 A+B, respectively. |
| `s21_F.npz`, `s42_F.npz`, `s84_F.npz` under `$out/most-ours/` and `joint_a_F.npz`, `joint_b_F.npz` under `$out/most-t20/` | `ids` and seven `(N, C)` raw logit arrays keyed by head name, such as `jsnl`. |

For new MIL runs, `ensemble/results/inputs.json` identifies the four
primary seed-42 evaluations and the runtime. The seed-42 member files
reuse the original rows and logits. The standard MOST member files
include KL only. The six feature heads remain in `joint_logits/`.

The [OARSI analysis](../src/kneeoa/numerics/oarsi.py) uses the verified
MOST files and their `run.json` records to score all five joint configurations.
Use the full numerical workflow for these exports and our three-seed runs.
The individual classification script accepts only the standard fields.

Within each fold, our ensembles, DenseNet121-DRS and Tiulpin 2018 sum
logits over seeds 21, 42 and 84. Tiulpin 2020 A+B averages the logits of
SE-ResNet-50 (A) and SE-ResNeXt-50 (B). Each ensemble produces one
prediction per knee and head before [scoring](experiments.md#evaluation-metrics).

## Verify saved metrics

The [classification script](experiments.md#individual-model-checks) recomputes
scores without loading checkpoints. After the example above, run the following
from the repository root in the [evaluation environment](environments.md#environments-by-task).
Choose a fresh private report directory each time.

```bash
PY="$(command -v python3)" bash scripts/evaluation/classification.sh \
  --runs "${p0:?Run the example above first}/P0_kl_oarsi_s42/attempt_01" \
  --models ours/kl_oarsi --datasets oai --check \
  --out "$HOME/kneeoa-private/joint-check-01"
```

| Field in `metrics.json` | Meaning |
| --- | --- |
| `dataset`, `task` | `oai` or `most`, and the training task `kl` or `kl_oarsi`. Both A and B use `kl_oarsi`. |
| `protocol_sha256` | Identifier of the fixed OAI split, also recorded for MOST. |
| `folds[0].kl.n` | Number of eligible knees for KL in fold 1. Indices 0–4 correspond to folds 1–5. |
| `folds[0].kl.{acc,f1,kappa}` | Overall accuracy, F1 weighted by reference grade counts (`zero_division=0`) and quadratic weighted kappa (QWK) for that fold and head. |
| `summary.kl.kappa.mean`, `summary.kl.kappa.std` | Arithmetic mean and population SD (`ddof=0`) of the five fold scores. Replace `kl` and `kappa` with another available head and metric. |

Keep full precision. For grading, the manuscript multiplies means and SDs by 100.
With `--check`, the script requires `metrics.json` and compares all fold
counts, scores and summaries. Expect `max_absolute_error` ≤ `1e-12`.
When checking both cohorts, any recorded checkpoints must agree. Even
without `--check`, the script checks the dataset, task and split if the file
exists. To verify training assignments, see the [training records](training-revisions.md).

## From predictions to manuscript results

Individual checks write [reports for the selected models](experiments.md#output-files)
such as `table_ii.csv` and `table_iii.csv`. For the full comparison, use the
following files under [`$out/numbers/`](reproduction.md#5-find-and-verify-the-results).
Grading scores already use the manuscript's ×100 scale.

| Manuscript result | CSV file and fields |
| --- | --- |
| Table II | `kl/kl_classification.csv`. Match `Model`, `Training` and `Members`. Read `OAI_QWK_mean` and `OAI_QWK_sd` or the corresponding `MOST_` columns. |
| Tables III and S6 | `oarsi/oarsi_classification.csv`. Match `dataset`, `head`, `model` and `members`. Use `qwk` for Table III and `acc` and `weighted_f1` for Table S6, with their `_sd` columns. |
| Table S3 | `cohort/constant_predictors.csv`. Compare `accuracy` with `zero_accuracy`. On OAI, the most frequent OSTM grade was 1, so `majority_accuracy` differs. |
| Tables VI and S7 | In `grid/grid_comparison.csv`, select the training `task` and `head`. The QWK difference (`delta`) is anatomical minus Grid41. For Table VI, panel C, see `OARSI macro` in `grid/grid_contrasts.csv`. |
| Figures 5, S1 and S2 | `kl/kl_confusion.csv` gives row percentages (`row_pct`). |
| Figure 6 | `oarsi/oarsi_confusion.csv` gives row fractions (`fraction`) for our single joint model on OAI. Multiply by 100 for percentages. |
| [MOST reweighting](numerics.md#most-grade-reweighting) on supplement p. 3 | `kl/kl_summary.csv` gives `MOST_qwk` and `MOST_standardized_qwk`. |

Confusion matrices pool counts across folds before normalizing each reference
grade row. Grading scores in the tables are calculated per fold and then
averaged. For attribution outcomes in Tables IV, V, S4 and S5, see the
[HiResCAM results](hirescam.md#reading-the-numerical-exports).
