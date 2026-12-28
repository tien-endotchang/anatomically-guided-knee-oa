# Anatomically-Guided Patches for Joint KL and OARSI Grading of Knee Osteoarthritis

Tzu-Tsen Hsieh\*, Tien-En Chang\*, Sidney Gharib, Frederic Lavoie and Herve Lombaert

\*Equal contribution.

We use **41 anatomically focused patches** along the knee joint margins to
grade knee osteoarthritis from a radiograph. Our multiple instance learning model
uses gated attention to combine the patches and predict the global Kellgren–Lawrence
(KL) grade. The joint model also predicts six Osteoarthritis Research Society
International (OARSI) grades for joint space narrowing and osteophytes.
The joint model has about 0.25 million parameters, just 3,096 more than the
KL-only model.

We train on the Osteoarthritis Initiative (OAI) and evaluate the same models
on the Multicenter Osteoarthritis Study (MOST) without further training.
We compare anatomical placement with a regular grid of 41 patches, vary the
OARSI loss weight and use HiResCAM to study which regions contribute to the
predicted KL grade.

[Model code](src/kneeoa/methods/ours/model.py) · [Study settings](docs/training-revisions.md) · [Tables and figures](#results-and-manuscript-guide) · [Citation](CITATION.cff)

Table II reports the following single-model KL scores. Values are mean ±
population SD of quadratic weighted kappa multiplied by 100 over five fits.
Each fit predicts the same 1,794 OAI test knees and 5,376 MOST knees.

| Model | Parameters | OAI | MOST |
| --- | ---: | ---: | ---: |
| KL only | 248,262 | 80.26 ± 0.41 | 82.75 ± 1.10 |
| Joint | 251,358 | 79.87 ± 0.24 | 82.67 ± 0.38 |

## Choose a workflow

| Goal | Start here | What you need |
| --- | --- | --- |
| Check the installation | [CPU check](#cpu-check) | Synthetic data and the three pinned HCGN source files |
| Train and test our two models on OAI | [OAI quick start](#train-our-models-on-oai) | Prepared OAI patches with KL and OARSI grades, one CUDA GPU |
| Evaluate on MOST | [External evaluation](docs/p0.md#external-evaluation) | Completed OAI run, OAI inputs and prepared MOST patches |
| Reproduce baseline comparisons and ablations | [Study workflow](docs/reproduction.md) | Both cohorts, landmarks, separately trained baselines and CUDA |
| Evaluate KL attribution | [HiResCAM and Quantus](docs/hirescam.md) | OAI test images, landmarks, patches and fitted models |
| Verify the original paper assets | [Author workflow](docs/publication.md) | Archived study outputs, selected cases, fonts and private references |

Use Python 3.11 and Bash on Linux or macOS. Run commands from the repository
root. A source ZIP works for the CPU check. Use a Git checkout for training
so that each run records its revision.

## CPU check

Start in a clean checkout before preparing study data. Review the
[source notices](THIRD_PARTY_NOTICES.md) and [HCGN setup](docs/hcgn.md#restore-the-study-files).
The setup command fetches three files from a fixed upstream revision and checks
their SHA-256 digests. For an authorized local copy, replace the download command
with `python tools/setup_hcgn.py --source /path/to/HCGN`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/publication.txt
python tools/setup_hcgn.py --download
bash scripts/check_cpu.sh
```

The check runs short training and inference tests on synthetic examples.
Expect `OK` with skips for private split checks and CUDA. It needs no study
images or weights. For subsequent runs, use `python tools/setup_hcgn.py --check`
and rerun the check offline. A passing check verifies code paths only.

## Data and access

| Resource | Where to start |
| --- | --- |
| OAI baseline (V00) images and grades | [OAI access instructions](https://www.oaiknowledgebase.com/about/FAQs/) |
| MOST baseline (M00) images and grades | [NIA AgingResearchBiobank](https://agingresearchbiobank.nia.nih.gov/studies/most/details) |
| Landmarks and patch extraction | [Input layouts and preparation](docs/inputs.md). Obtain BoneFinder, its models and the landmark files separately. |
| OAI split assignments | [Included index](manifests/oai/split_index.csv). Two columns give the original split and validation fold or exclusion, without IDs or grades. |
| Trained weights | Train locally or use compatible checkpoints you are authorized to access. Study weights are not distributed here. |

The index requires the same ordered set of 8,953 eligible knees. After nine
landmark exclusions, the five participant-level folds share one held-out test
set. Keep all data, reconstructed IDs, model outputs and run directories
outside the repository. Follow the applicable [data and source terms](docs/release-review.md).

## Train our models on OAI

This path requires only OAI and the primary model environment. You can skip
the CPU check, HCGN, other baselines and MOST. Start in a new shell and follow
the [input guide](docs/inputs.md) to install `requirements/ours.txt` and
prepare the OAI HDF5 with all seven label fields. Keep that environment active.
The commands below preserve paths set in the input guide and otherwise use
the default examples. Adjust them for your installation.

```bash
export KNEEOA_OAI_H5="${KNEEOA_OAI_H5:-$HOME/kneeoa-private/oai_v00/V00_knee_patches_patient_grouped_16_100_all_feature.h5}"
export KNEEOA_SPLIT_DIR="${KNEEOA_SPLIT_DIR:-$HOME/kneeoa-private/splits}"
out="$HOME/kneeoa-private/primary-01"
bash scripts/methods/ours_p0.sh check --out "$out"
```

The check can run on CPU. It restores the study split if needed and verifies
both tasks across five folds. Expect `Verified P0 settings and five training partitions for both tasks`.
For training, select one available CUDA GPU and keep the same paths.

```bash
export CUDA_VISIBLE_DEVICES=0
bash scripts/methods/ours_p0.sh train --out "$out"
bash scripts/methods/ours_p0.sh test-oai --out "$out"
```

The [primary training guide](docs/p0.md) lists the checkpoint and metric paths.
These runs fit both models with seed 42. New fits can vary across devices.

## Full comparison and author verification

Train the [baselines](docs/baselines.md) in their respective environments
before running `command_reproduce.sh all`. The [study workflow](docs/reproduction.md)
uses those baseline outputs, trains our models and ablations, and produces
new scores, tables and confusion matrices. The [author workflow](docs/publication.md)
compares outputs from the archived fits with the original references.
The exact radiograph panels also require the authors' fixed case selection.

```bash
bash command_reproduce.sh --help
bash command_explainability.sh --help
bash command_publication.sh --help
```

## Results and manuscript guide

| Manuscript | Analysis | Guide |
| --- | --- | --- |
| Table I, Table S1 | Cohorts and participant-level folds | [Inputs](docs/inputs.md) |
| Tables II–III, S3, S6 | KL and OARSI grading on OAI and MOST | [Classification](docs/experiments.md) |
| Tables IV–V, S4–S5 | Anatomical associations and Quantus | [Attribution](docs/hirescam.md) |
| Tables VI, S7 | Anatomical vs. regular-grid placement | [Grid41](docs/grid41.md) |
| Table S2 | OARSI loss weights, validation only | [Numerical stages](docs/numerics.md) |
| Figures 1–4 | Workflow, sampling, features and anatomical masks | [Figure production](docs/publication.md) |
| Figures 5–6, S1–S2 | Confusion matrices | [Classification](docs/experiments.md) |
| Figure 7 | Nine selected knees with predicted-KL heatmaps | [Display settings](docs/hirescam.md) |

The [asset inventory](src/kneeoa/publication/inventory.py) maps printed figure
numbers to source filenames. Smoothing and final peak scaling in Figures 1
and 7 are display steps. They do not enter Tables IV and V.

## Citation and acknowledgments

Please cite the accompanying manuscript using [CITATION.cff](CITATION.cff).
We thank the OAI and MOST participants, study teams and authors of the
[baseline implementations](docs/baselines.md). The [MIT license](LICENSE)
covers our own contributions. See [third-party notices](THIRD_PARTY_NOTICES.md)
for upstream sources, applicable restrictions and separate downloads.
