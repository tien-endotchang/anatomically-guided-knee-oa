# HCGN baseline

This package adapts Yang, Tang, Zou and Dai, "HCGN: Hierarchical Convolution and
Graph Network for Predicting Knee Osteoarthritis" (EasyChair Preprint 15330,
2024), and the
[authors' code](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc886)
to the [shared evaluation](experiments.md). We run the paper's best setting,
HCGN CN-Ti 384 (32.2 M parameters, 32 GFLOPs per image). This repository contains no author checkpoints or patient data.

## Restore the study files

Use Python 3.11 from the repository root. Read the [source notices](../THIRD_PARTY_NOTICES.md)
before use. After setup, verify the local files
offline with `python tools/setup_hcgn.py --check`.

For a source snapshot without the files, run **one** of these commands
before importing the HCGN model or running the full CPU check.

```bash
# Download only the three pinned source files from the authors' repository.
python tools/setup_hcgn.py --download

# Alternatively, use a local copy of that upstream revision with LF endings.
python tools/setup_hcgn.py --source /path/to/HCGN
```

The [setup tool](../tools/setup_hcgn.py) takes `HCGN.py`, `convnext_fcn.py`
and `gcn_lib/torch_edge.py` from [revision 32bc886](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc88665a409ca3c0b428a351c8081856b9b184).
It checks all three SHA-256 digests, applies the original study's packaging
changes in memory and checks the output bytes against [the training revision](training-revisions.md)
before writing any files. These changes consist of source notes, import paths
and removal of unused factories and attention pooling. The active layers are
unchanged. The tool does not run upstream code, fetch weights or train a model.

An intact installation skips all downloads. A missing file can be restored by
running the same command again. If a file differs, the tool stops. Save local
edits and check your source version before retrying in a clean directory.

## Implementation

Code lives in `src/kneeoa/methods/hcgn/`:

| File | Role |
|---|---|
| `sources.py`, `roi.py`, `preprocessing.py` | DICOM and BoneFinder ROI cache, copied from DenseNet-DRS with a 384 px ROI |
| `dataset.py` | Shared-fold datasets, the authors' augmentation and normalization |
| `model.py`, `convnext_fcn.py`, `torch_edge.py` | HCGN, ConvNeXt-T backbone and KNN graph from the authors' code |
| `train.py` | Study settings, model builder, one training and validation epoch |
| `train_k_fold.py` | Five-fold training on the shared QC v2 folds, as Ours' `train_k_fold` |
| `inference_k_fold.py` | OAI test or MOST inference per fold, as Ours' `inference_k_fold` |
| `debug.py` | Debug output folder, and a check that every fold has local train and validation knees |
| `simulate.py` | Full five-fold run on synthetic data, to see the outputs |
| `model_stats.py` | Input size, parameters and FLOPs |

## Study design

One model, `hcgn/kl`: HCGN with a ConvNeXt-Tiny backbone (ImageNet-22k weights,
as in the authors' code), 384 x 384 input, k = 1 and one GAT head (the README
settings), seed 42.

It uses the frozen QC v2 protocol from `kneeoa.data.cv_protocol`: 7,150 OAI V00
development knees in five patient-grouped folds, 1,794 held-out OAI test knees
and 5,376 MOST M00 knees. The paper's random 8:2 split by knee, without a
validation set, is not used. Each selected fold checkpoint predicts the full OAI
test set and MOST without fine-tuning.

## Method

### Input

The paper crops YOLOv7 boxes enlarged 1.4 times; the detector, its training data
and the cropping code are not released. Here the ROI is the DenseNet-DRS ROI
(branch feature/christine-baselines, c48ce20): centre halfway between the femoral
(points 12, 24) and tibial plateau (47, 63) midpoints, rotation from the plateau,
a 140 mm square at native spacing, MONOCHROME1 inverted, clipped at the ROI's 5th
and 99th percentiles, neither knee flipped. The only change is the output size,
384 x 384 uint8 PNG, so the cache is built separately in `runs/hcgn_qcv2/inputs`.
The grayscale ROI is copied to three channels and normalized with the authors'
mean 0.6613 and SD 0.2123.

### Model

`model.py`, `convnext_fcn.py` and `torch_edge.py` are the authors' files with
import changes only. The ConvNeXt-T backbone is split into its four stages; after
stages 1 to 3 a GAT module runs a `GATConv` (PyTorch Geometric), LayerNorm, GELU,
a 1x1 convolution and a ConvNeXt-style block ("Feature Transformation"), with a
residual connection. The head is global average pooling, LayerNorm and a
two-layer MLP with dropout (including dropout on the logits).

The released code differs from the paper text, and we keep the code:

- Graph nodes are the pixels of each feature map, with the channels as features.
  The paper describes channels as nodes.
- The KNN indices are computed over channels of a reshaped (not permuted) map and
  passed to `GATConv` without per-sample offsets. With k = 1 every KNN edge is a
  self-loop, so after `GATConv` replaces self-loops each node attends only to
  itself and the GAT acts as a per-pixel linear layer. `tests/test_hcgn.py`
  checks this.
- The GAT output is reshaped back to the feature map without a transpose.

### Training

As in the authors' `train.py` and README: SGD with Nesterov momentum 0.9 and
weight decay 0.001, learning rate 0.0001 for the backbone and 0.001 for the
GAT, FT and head layers, batch 8, label smoothing 0.1, both learning rates divided
by 10 after 7,500 steps without a better test accuracy (here: validation accuracy,
see below). Training augmentation, in the code's fixed order: colour jitter (brightness and saturation 0.33), horizontal
flip (p = 0.5), random affine (rotation within 10 degrees, scale 0.9 to 1.1).
Each fold reseeds, shuffles and drops the last partial batch.

Where the paper text and the released code disagree (model and training), we
follow the code, as decided by the team on 2026-12-15. Deliberate differences
from the paper and code:

| Item | Paper or code | Here | Reason |
|---|---|---|---|
| Data and split | YOLOv7 crops, random 8:2 split by knee | DICOM ROI, shared QC v2 folds | Same inputs and folds for every model |
| ROI | YOLOv7 box x1.4, resized | DenseNet-DRS 140 mm ROI at 384 px | Detector not released |
| Checkpoint | Best test accuracy | First epoch with the best validation accuracy | Authors' criterion, without test-set selection |
| LR plateau metric | Test accuracy every 50 steps | Validation accuracy every epoch | Authors' criterion, without the test set |
| Length | 100,000 iterations (README: 500,000) | 140 epochs (about 100,000 iterations at batch 8) | Follows the paper text |
| Plateau patience | 150 evaluations x 50 steps | 10 epochs | Same 7,500 steps |
| Vertical flip | Paper text only | Not used | Follows the code |
| Loss | Paper: cross-entropy | Cross-entropy with label smoothing 0.1 | Follows the code (README) |
| Optimizer | Paper: SGD, momentum 0.9 | SGD with Nesterov momentum 0.9 | Follows the code |
| GPUs and batch | Paper: batch 8; code: 8 per GPU on 2 x A100 (16 per step) | One GPU, batch 8 | Follows the paper text |
| cuDNN | Disabled in the code | Enabled, deterministic | Runtime at 384 px |

### Inference

Each fold checkpoint reports the softmax of its logits on the full OAI test set
and MOST. Scores use the shared `kneeoa.evaluation.classification.score`:
accuracy, support-weighted F1 with `zero_division=0` and quadratic weighted kappa,
per fold, then mean and SD (ddof 0). With `--skip-complete`, a finished output
whose `completed.json` matches the same checkpoints, ROI cache and file hashes is
skipped. Any other existing output stops the run.

## Running

Use [these packages](../requirements/hcgn.txt) and matching CUDA builds of torch
and torchvision. `torch_scatter` is not needed. ConvNeXt-T downloads the authors'
ImageNet-22k checkpoint from `dl.fbaipublicfiles.com` on first use.

On Mario, from a clean checkout, one command does everything: installs the
missing HCGN packages into the environment, builds the ROI caches, trains the five
folds, tests on OAI and MOST, runs the shared evaluator `--check` and packs the
private results as `~/hcgn_qcv2_results.tgz` (no ROI images, weights or
checkpoints). It asks for one GPU; run it in tmux.

```bash
bash -e command_hcgn.txt all
```

Or one job per call:

```bash
bash -e command_hcgn.txt prepare   # once, first
bash -e command_hcgn.txt train     # five folds, then OAI test and MOST
bash -e command_hcgn.txt test      # only to rerun the tests of trained folds
```

The launcher uses the active `python3` unless you set `PY`. Check the
[baseline paths](baselines.md#local-paths) and install `timm` and `torch_geometric`
in that environment. Output goes
to `runs/hcgn_qcv2/`, with one log per job in `logs/`. A rerun skips complete
folds and verified inference outputs. It stops, and keeps the files, when a fold
or inference output is incomplete or differs, or when the Git revision changed.

Elsewhere, use `scripts/methods/hcgn.sh` with the paths in environment variables
(`PY`, `DEVICE`, `ROI_DIR`, `OAI_IMAGES`, `OAI_POINTS`, `MOST_ROOT`,
`KNEEOA_OAI_H5`, `KNEEOA_MOST_H5`, `KNEEOA_RUNS`).

### Local debug run

```bash
bash scripts/methods/hcgn_local.sh
```

It runs the tests, builds a sample cache from `data/OAI/V00`, trains all five
folds for two epochs on CPU with whatever local knees fall in each fold, and
predicts the local test knees with each fold, in a new `runs/local_hcgn_<time>/`.
Never use debug outputs for the study.

Every fold needs at least 4 local training knees and one local validation knee.
Check this first; it lists the patients to copy (DICOM into `data/OAI/V00`,
`<id>_L.pts` and `<id>_R.pts` into `data/OAI/V00/bonefinder_pts`):

```bash
PYTHONPATH=src python -m kneeoa.methods.hcgn.debug --images data/OAI/V00
```

To see a complete five-fold run (train/fold1-5, five test prediction files and
`metrics.json` with mean and SD) without any data, use synthetic knees and
random weights on CPU (about 2 minutes; the scores mean nothing):

```bash
PYTHONPATH=src python -m kneeoa.methods.hcgn.simulate
```

It writes to a new `runs/sim_hcgn_<time>/`.

## Outputs

```text
runs/hcgn_qcv2/
├── REVISION                  Git commit of the run; a different commit stops every job
├── logs/{prepare,train,test}.log
├── locks/<job>.lock
├── environment/<UTC time>.json
├── splits_qc_v2/             restored shared split
├── torch_home/               ConvNeXt-T ImageNet-22k checkpoint
├── inputs/
│   ├── oai/roi/<knee ID>.png 8,944 images, 384 x 384 uint8, with manifest/summary/review/verified.json
│   └── most/                 same files for MOST M00
└── hcgn/kl/
    ├── train/fold{1-5}/      settings.json, history.jsonl (seconds per epoch), best.pt, complete.json (seconds per fold)
    ├── oai/                  test_pred_fold{1-5}.npz, metrics.json, completed.json
    └── most/                 same files as oai/
```

The shared evaluator reads `hcgn/kl/{oai,most}/`, the name already listed in
`kneeoa.evaluation.classification.MODELS`. Keep the whole job folder in private
storage and out of Git.

## Tests

```bash
PYTHONPATH=src python -m unittest tests.test_hcgn -v
```

The tests use synthetic data and random weights: ROI size and cache checks, fold
and test datasets, the model output, the k = 1 self-loop behaviour, two-fold
training outputs, checkpoint checks, predictions and skipping verified inference.
The training test runs the 384 px model on CPU in under a minute.
