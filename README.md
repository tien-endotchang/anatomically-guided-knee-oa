# Anatomically-Guided Patches for Joint KL and OARSI Grading of Knee Osteoarthritis

Tzu-Tsen Hsieh\*, Tien-En Chang\*, Sidney Gharib, Frederic Lavoie and Herve Lombaert

\*Equal contribution.

We developed a compact multiple instance learning (MIL) model for grading
knee osteoarthritis on radiographs. It predicts the global Kellgren–Lawrence
(KL) grade and six local Osteoarthritis Research Society International
(OARSI) grades for joint space narrowing and osteophytes.

All models in our comparison use BoneFinder landmarks for knee localization.
We also use individual landmarks to center **41 anatomically-focused patches
per knee**. The MIL model aggregates their features with gated attention.

We trained the KL-only and joint models on the Osteoarthritis Initiative
(OAI) and evaluated them on held-out OAI knees and the Multicenter
Osteoarthritis Study (MOST) without fine-tuning.
We used positive HiResCAM to explain each model's predicted KL grade.

[Model code](src/kneeoa/methods/ours/model.py) · [OAI quick start](#train-our-models-on-oai) · [Data splits](#oai-split-verification) · [Tables and figures](#results-and-manuscript-guide) · [Citation](CITATION.cff)

## Main results

We report quadratic weighted kappa (QWK × 100) for our single models.
KL scores are the mean ± population SD across five folds. Each fold used
the same test knees (1,794 on OAI and 5,376 on MOST). Mean OARSI QWK gives
equal weight to each of the six features. Parameter counts cover grading only.

| Model | Grading parameters | OAI KL | OAI mean OARSI | MOST KL |
| --- | ---: | ---: | ---: | ---: |
| KL-only | 248,262 | 80.26 ± 0.41 | — | 82.75 ± 1.10 |
| Joint | 251,358 | 79.87 ± 0.24 | 69.11 | 82.67 ± 0.38 |

On OAI, anatomical placement improved our joint model's KL QWK by 2.85 points
and mean OARSI QWK by 3.79 points compared with a regular grid of 41 equally
sized patches ([Grid41](docs/grid41.md#grid-geometry)).

Both [Tiulpin 2020 joint models](docs/tiulpin2020.md) achieved higher QWK
for KL and all six OARSI features in both cohorts. Our joint model used
less than 1% of the grading parameters of either model.

[Reweighting MOST](docs/numerics.md#most-grade-reweighting) to match the
OAI test grade distribution reduced our joint model's KL QWK from 82.67
to 78.70.

## Choose a workflow

| Goal | Start here | What you need |
| --- | --- | --- |
| Train and test our two models on OAI | [OAI quick start](#train-our-models-on-oai) | OAI patches and grades, one CUDA GPU |
| Evaluate KL on MOST | [MOST KL grading](#most-kl-grading) | Completed OAI training, OAI inputs and MOST patches |
| Compare all six OARSI features on MOST | [MOST OARSI evaluation](#most-oarsi-grading) | Joint models, additional seeds, MOST inputs and labels |
| Reproduce comparisons and ablations | [Full comparison](#reproduce-the-full-comparison) | Both cohorts, landmarks, separately trained baselines and CUDA |
| Evaluate KL attribution | [HiResCAM and Quantus](docs/hirescam.md) | OAI test images, landmarks, patches and trained models |
| Test the installation without study data | [CPU check](#cpu-check) | CPU and three HCGN source files |

Use Python 3.11 and Bash. Run commands from the repository root and use a
Git checkout for training so each run records its revision. You can run the
CPU checks on Linux or macOS. Training requires [CUDA](docs/environments.md#devices-and-training).

## Data and access

| Resource | Where to start |
| --- | --- |
| OAI baseline (V00) images and grades | [OAI access instructions](https://www.oaiknowledgebase.com/resource-library/about-oai/) |
| MOST baseline (M00) images and grades | [NIA AgingResearchBiobank](https://agingresearchbiobank.nia.nih.gov/studies/most/details) |
| Patches | [Prepare the inputs](docs/inputs.md) from radiographs, grades and existing BoneFinder landmark files. You can skip extraction if you have compatible HDF5 files. |
| Trained weights | Train locally or use compatible checkpoints you are authorized to access. The study weights are not distributed here. |

Obtain BoneFinder and its models separately if you need to generate landmarks.
Keep study data, reconstructed IDs and run outputs outside the repository.
Follow the data-use agreement for each cohort. The software license does
not cover study data or derived materials. See the
[third-party notices](THIRD_PARTY_NOTICES.md) for source and licensing information.

### OAI split verification

The [split index](manifests/oai/split_index.csv) contains no IDs or grades.
[Reconstructing the split](docs/inputs.md#3-restore-the-oai-split) requires
the same 8,953 KL-graded knees in the original order. After excluding nine
knees during landmark quality control, we used 7,150 for training and validation.
All five folds held out the same 1,794 knees from 902 participants for testing.

The [reconstruction code](src/kneeoa/data/generate_cv_folds.py) combines
the index with your local OAI data. Before training, the
[split checks](src/kneeoa/data/cv_protocol.py) verify that no participant
appears in more than one partition within a fold and that each of the 7,150
knees enters validation exactly once. The [trainer](src/kneeoa/methods/ours/p0_fit.py)
reads the verified training and validation IDs directly.

## Train our models on OAI

This workflow requires only OAI and our model dependencies. You can skip
HCGN, the other baselines, MOST and the synthetic CPU check.

### Prepare the inputs

In a new shell, follow [steps 1–3 of the input guide](docs/inputs.md) to
install `requirements/ours.txt`, prepare the OAI HDF5 file with all seven
grade fields and restore the split. Keep that environment active and leave
`KNEEOA_OAI_H5` and `KNEEOA_SPLIT_DIR` set.

### Check the data splits

Choose a new output directory outside the repository. Keep the same `out`
value for training, evaluation and reading the results.

```bash
out="$HOME/kneeoa-private/primary-01"
bash scripts/methods/ours_p0.sh check --out "$out"
```

This step runs on CPU and checks the split, label counts and class weights
using your OAI data. The script refers to the two primary models as `P0`.
Expect `Verified P0 settings and five training partitions for both tasks`.

### Train and evaluate

The [training script](scripts/methods/ours_p0.sh) trains each model for
200 epochs per fold with seed 42 (ten runs in total). Training requires
one visible CUDA GPU. Keep the GPU allocation set by your scheduler.
For manual selection, see the [device setup instructions](docs/environments.md#devices-and-training).

```bash
(
  set -eu
  bash scripts/methods/ours_p0.sh train --out "$out"
  bash scripts/methods/ours_p0.sh test-oai --out "$out"
)
```

For grading, `--mil-inference-device auto` uses CUDA when available and
CPU otherwise. Each fold saves the seed-42 logits for the ensemble. Keep
the [evaluation files](docs/p0.md#grading-device-and-verification) together.
See [checkpoint selection](docs/p0.md#checkpoint-selection) and
[how to resume training](docs/p0.md#resume-training).

### Read the results

After `test-oai`, run the following command in the same shell. It prints
both KL scores (Table II) and the joint model's mean OARSI QWK (Table VI)
on the paper's ×100 scale. It averages the six unrounded OARSI feature means.

```bash
python3 - "${out:?Set out to your OAI run directory}" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
files = {
    "KL-only": root / "P0_kl_s42/attempt_01/ours/kl/oai/metrics.json",
    "Joint": root / "P0_kl_oarsi_s42/attempt_01/ours/kl_oarsi/oai/metrics.json",
}
for label, path in files.items():
    summary = json.loads(path.read_text())["summary"]
    kl = summary["kl"]["kappa"]
    print(f"{label} KL QWK = {100 * kl['mean']:.2f} ± {100 * kl['std']:.2f}")
    if label == "Joint":
        features = ("jsnl", "jsnm", "ostl", "osfl", "ostm", "osfm")
        oarsi = mean(summary[f]["kappa"]["mean"] for f in features)
        print(f"Joint mean OARSI QWK = {100 * oarsi:.2f}")
PY
```

Compare your output with the [main results](#main-results). New training
runs can vary across devices.

## Evaluate on MOST

### MOST KL grading

Follow [step 4 of the input guide](docs/inputs.md#4-external-evaluation-on-most)
to set `KNEEOA_MOST_H5`. Keep the OAI inputs and the same `out` directory
from training. Evaluate both models without fine-tuning.

```bash
bash scripts/methods/ours_p0.sh test-most --out "$out"
```

Both models write KL scores to `most/metrics.json` in each
[model folder](docs/p0.md#find-the-results). The joint model also saves
logits for KL and all six OARSI features in `most/joint_logits/` during
the same forward pass.

### MOST OARSI grading

For the six OARSI features in Tables III, S3 and S6, follow the
[full comparison workflow](docs/reproduction.md). The `most-t20` and
`most-ours` stages check the saved logits against the checkpoints and
prepare the five joint configurations for scoring. These comparisons require the additional training seeds, baseline
outputs and [MOST feature labels](docs/most-oarsi.md#reference-grades).

## Reproduce the full comparison

Start with the [study workflow](docs/reproduction.md) to prepare both
cohorts and the shared split. Run the [Grid41 check](docs/reproduction.md#check-grid41-before-training)
on CPU to verify both patch placements. Then train and evaluate the [baselines](docs/baselines.md)
in their respective environments. The remaining stages train
our models, run the ablations, evaluate grading and attribution, and
generate new tables and confusion matrices. The `all` command requires
the baseline results to be available in advance.

## Results and manuscript guide

| Manuscript | Analysis | Guide |
| --- | --- | --- |
| Table I, Table S1 | Cohorts and participant-level folds | [Inputs](docs/inputs.md) |
| Tables II–III, S3, S6 | KL and OARSI grading on OAI and MOST | [Classification](docs/experiments.md#classification) |
| Tables IV–V, S4–S5 | Anatomical associations and Quantus | [Attribution](docs/hirescam.md) |
| Tables VI, S7 | Anatomical vs. regular-grid placement | [Grid41](docs/grid41.md#interpret-the-comparison) |
| Table S2 | OARSI loss weights, validation only | [Numerical stages](docs/numerics.md) |
| Figures 1–4 | Workflow, patch placement, features and anatomical masks | [Figure production](docs/publication.md) |
| Figures 5–6, S1–S2 | Confusion matrices | [Classification](docs/experiments.md#classification) |
| Figure 7 | Nine selected knees with predicted-KL heatmaps | [Display settings](docs/hirescam.md#methods-and-display) |
| Supplement p. 1 | MOST landmark overlap | [Sensitivity analysis](docs/numerics.md#most-landmark-overlap) |
| Supplement p. 3 | MOST grade reweighting | [Grade distributions](docs/numerics.md#most-grade-reweighting) |

The [asset inventory](src/kneeoa/publication/inventory.py) maps printed
figure numbers to source filenames.

## CPU check

This installation test is optional for our two primary models. It runs short
training and inference tests on synthetic examples, including baselines.
It needs no study images, weights or GPU. A source ZIP works for this check.

Start in a clean checkout and a separate environment. Review the
[HCGN source notice](THIRD_PARTY_NOTICES.md#hcgn) and [HCGN setup](docs/hcgn.md#restore-the-study-files).
The setup command downloads three HCGN source files from a fixed revision
and verifies their checksums. For an authorized local copy, replace the
download command with `python tools/setup_hcgn.py --source /path/to/HCGN`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/publication.txt
python tools/setup_hcgn.py --download
bash scripts/check_cpu.sh
```

Expect `OK` with skips for private split checks and CUDA. To obtain study
metrics, use the [OAI workflow](#train-our-models-on-oai).

## Verify archived study outputs

The [training and verification summary](docs/training-revisions.md) describes
the original runs. The [author workflow](docs/publication.md#author-workflow)
compares archived outputs with private reference files and uses the authors'
original case selection for the radiograph panels. Independent runs use the
[full comparison workflow](docs/reproduction.md).

The [v1.0.0 archive](archive/v1.0.0/README.md) preserves earlier reports
and experimental configurations.

## Citation and acknowledgments

Please cite the accompanying manuscript using [CITATION.cff](CITATION.cff).
We thank the OAI and MOST participants, study teams and authors of the
[baseline implementations](docs/baselines.md). The [MIT license](LICENSE)
covers our own contributions. See [third-party notices](THIRD_PARTY_NOTICES.md)
for upstream sources, applicable restrictions and separate downloads.
