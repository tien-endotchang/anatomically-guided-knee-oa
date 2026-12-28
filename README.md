# Anatomically-Guided Patches for Joint KL and OARSI Grading of Knee Osteoarthritis

Tzu-Tsen Hsieh\*, Tien-En Chang\*, Sidney Gharib, Frederic Lavoie and Herve Lombaert

\*Equal contribution.

This repository accompanies the manuscript. A gated attention model combines 41
patches along the knee joint margins. One configuration predicts the overall
Kellgren–Lawrence (KL) grade. The joint model also grades two joint space
narrowing and four osteophyte features using the OARSI scale.

The experiments compare anatomical placement with a regular grid at the same
input size, evaluate transfer from OAI to MOST, and relate predicted-KL HiResCAM
maps to local radiographic findings. [Model code](src/kneeoa/methods/ours/) ·
[Experiment map](docs/experiments.md) · [Study settings](docs/training-revisions.md)

## Choose a workflow

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Check installation and code paths | [CPU check](#cpu-check) | Synthetic examples only |
| Train the primary models | [KL-only and joint training](docs/p0.md) | Prepared cohorts, splits and CUDA |
| Run the comparison and ablations | [Study workflow](docs/reproduction.md) | Authorized data, landmarks, baseline runs and CUDA |
| Evaluate explanations | [HiResCAM and Quantus](docs/hirescam.md) | Radiographs, landmarks and fitted models |
| Rebuild the paper assets | [Author workflow](docs/publication.md) | Archived predictions, explanation scores, author inputs and references |

## CPU check

Use Linux or macOS with Python 3.11. For full study runs, clone the repository
so the launchers can record a Git commit. A source ZIP is sufficient for the
CPU check. Run the following commands in the repository root. Review the [source notices](THIRD_PARTY_NOTICES.md)
before obtaining third-party code. The HCGN step retrieves three files from
the authors at a fixed revision and checks their contents. To use a local
copy instead, replace that step with `python tools/setup_hcgn.py --source /path/to/HCGN`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/publication.txt
python tools/setup_hcgn.py --download
bash scripts/check_cpu.sh
```

This check exercises the pipeline with small synthetic datasets, including
short training loops. It needs no patient images or study weights. Tests
requiring private splits or a CUDA device can be skipped automatically.
For subsequent offline checks use `python tools/setup_hcgn.py --check`.

## Data and training

Obtain authorized OAI V00 and MOST M00 radiographs, grading tables and
landmarks separately. The [input guide](docs/inputs.md) describes file layouts
and reconstruction of the participant-level splits. The two-column split
index contains assignments in the original eligible-knee order. It contains
no participant IDs or grades. Keep data, predictions and jobs private.

Use a separate environment for each [baseline](docs/baselines.md) as described
in the [environment guide](docs/environments.md). For the primary experiments
use the [per-knee BatchNorm training commands](docs/p0.md). Run the following
from the root for the full stage list and input options.

```bash
bash command_reproduce.sh --help
bash command_explainability.sh --help
bash command_publication.sh --help
```

An independent run produces new predictions. Even with fixed seeds, training
can vary across devices. The author checks compare saved products with frozen
references. See [what the release contains](docs/release-review.md) for the
boundary between these workflows.

## Results and manuscript guide

Table II reports the following single-model KL scores. Values are mean ±
population SD of quadratic weighted kappa multiplied by 100 over five fits.
Each fit predicts the same 1,794 OAI test knees and 5,376 MOST knees.

| Model | Parameters | OAI | MOST |
| --- | ---: | ---: | ---: |
| KL only | 248,262 | 80.26 ± 0.41 | 82.75 ± 1.10 |
| Joint | 251,358 | 79.87 ± 0.24 | 82.67 ± 0.38 |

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

Please cite the manuscript using [CITATION.cff](CITATION.cff). The study used
OAI and MOST data. We acknowledge the data contributors and the authors of the
[baseline implementations](docs/baselines.md). See the project [license](LICENSE)
and [third-party notices](THIRD_PARTY_NOTICES.md) for applicable terms.
