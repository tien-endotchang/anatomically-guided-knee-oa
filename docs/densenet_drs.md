# DenseNet-DRS and AntonyCNN baselines

This package adapts Mikhaylichenko and Demyanenko, "Automatic Grading of Knee
Osteoarthritis from Plain Radiographs Using Densely Connected Convolutional
Networks" (AIST 2020, CCIS 1357), and the
[authors' code](https://github.com/almikh/grading-knee-oa-using-densenets/tree/1e410c9)
to the [shared evaluation](experiments.md). The same code trains the AntonyCNN
baseline that the paper reproduces. This repository contains no author
checkpoints or patient data.

Code lives in `src/kneeoa/methods/densenet_drs/`:

| File | Role |
|---|---|
| `sources.py`, `roi.py`, `preprocessing.py` | DICOM and BoneFinder ROI cache, adapted from Tiulpin 2020 (b4eb654) |
| `dataset.py` | Shared-fold datasets, augmentation and evaluation transforms |
| `custom_models.py` | `AntonyCnn`, `densenet121_model` (and the unused `densenet161_model`) from the authors' code |
| `train.py` | Five-fold training on the shared QC v2 folds |
| `inference_k_fold.py` | OAI test or MOST inference per fold, single model or DRS ensemble, as Ours' `inference_k_fold` |
| `debug.py` | Local knees per fold for the CPU debug run |

## Study design

| Key | Model | Seeds | Use |
|---|---|---|---|
| `antonycnn` | AntonyCNN, trained from scratch | 42 | Single model |
| `densenet121` | DenseNet121, ImageNet weights | 42 | Single model |
| `densenet121_drs` | Three DenseNet121 per fold | 42, 21, 84 | DRS ensemble |

The study uses DenseNet121 (decided 2026-12-14); DenseNet161 is not run.
Table II reports `antonycnn` and the `densenet121_drs` ensemble, as in the paper's
DenseNet121-DRS. The single-seed `densenet121` can be scored on request with
`--models densenet_drs/densenet121/kl`.

Every model uses the frozen QC v2 protocol from `kneeoa.data.cv_protocol`:
7,150 OAI V00 development knees in five patient-grouped folds, 1,794 held-out
OAI test knees and 5,376 MOST M00 knees. The authors' `StratifiedKFold` split by
knee is not used, because it can put both knees of one patient on different sides.
Each selected fold checkpoint predicts the full OAI test set and MOST without
fine-tuning.

## Method

### Input

The paper uses the Chen et al. (2019) 224 px knee crops, which came from the
authors' own detector and are not reproducible from raw DICOM. Here the ROI
follows Tiulpin 2020 instead: centre halfway between the femoral (points 12, 24)
and tibial plateau (47, 63) midpoints, rotation from the plateau, a 140 mm square
sampled with one inverse affine at native spacing (ImagerPixelSpacing, then
PixelSpacing), MONOCHROME1 inverted, clipping at the ROI's 5th and 99th
percentiles. Unlike Tiulpin 2020, the ROI is resized bilinearly straight to
224 x 224 uint8 PNG and neither knee is flipped, matching the paper's data. The
cache records the transform, angle, padding and checksums. The grayscale ROI is
copied to three channels and normalized with mean 0.5 and SD 0.5.

### Training

As in the paper and code: cross-entropy, Adam at 0.001 with weight decay 0.0001,
learning rate times 0.95 every 5 epochs, batch 64, 75 epochs. Training
augmentation applies, in random order, colour jitter (brightness and saturation
0.33), horizontal flip (p = 0.5) and random affine (rotation within 10 degrees,
scale 0.9 to 1.1). Each fold reseeds, shuffles and drops the last partial batch.
With `--skip-complete`, `train.py` skips folds already finished with the same
settings and stops at a partial or different fold directory.

Deliberate differences from the paper, decided by the team on 2026-12-14:

| Item | Paper or code | Here | Reason |
|---|---|---|---|
| Data and split | Chen 2019 crops, split by knee | DICOM ROI, shared QC v2 folds | Same inputs and folds for every model |
| AntonyCNN optimizer | Text mentions SGD with Nesterov | Adam, as for DenseNet | One training recipe |
| Validation | Released code augments it | No augmentation | Deterministic selection |
| Augmentation order | Code: fixed order | Random order | Follows the paper text |

### Inference

A single model reports the softmax of its logits. The DRS ensemble sums the
logits of the three seeds from the same fold, then applies softmax, as in the
authors' `test_ensemble.ipynb`. Scores use the shared
`kneeoa.evaluation.classification.score`: accuracy, support-weighted F1 with
`zero_division=0` and quadratic weighted kappa, per fold, then mean and SD (ddof 0).

As in Ours, `inference_k_fold.py` handles one dataset per run (`--dataset oai` or
`most`) and loops over the five fold checkpoints. `--mode single` uses one seed
and `--mode ensemble` the DRS seeds. With `--skip-complete`, a finished output
whose `completed.json` matches the same checkpoints, ROI cache and file hashes is
skipped. Any other existing output stops the run.

## Running

Use [these packages](../requirements/densenet-drs.txt) and matching CUDA builds of
torch and torchvision. DenseNet downloads torchvision's ImageNet weights on
first use. On Mario, make the environment once, outside the repository
(the command file never installs anything):

```bash
python3.11 -m venv ~/venvs/densenet-drs
~/venvs/densenet-drs/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url https://download.pytorch.org/whl/cu128        # as Mario's Joint venv
grep -vE '^torch(vision)?==' requirements/densenet-drs.txt | ~/venvs/densenet-drs/bin/python -m pip install -r /dev/stdin matplotlib
~/venvs/densenet-drs/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The last line must end with `True`. The second step leaves torch as installed.
Set `export PY="$HOME/venvs/densenet-drs/bin/python"` for the example above.
The default is the active `python3`. Set [baseline paths](baselines.md#local-paths)
before starting the launcher. From a clean
checkout, one tmux window per model, both on the same GPU:

```bash
CUDA_VISIBLE_DEVICES=1 bash -e command_densenet_drs.txt all antonycnn
CUDA_VISIBLE_DEVICES=1 bash -e command_densenet_drs.txt all densenet121
```

`all` runs `prepare` (shared: if both start together, the second waits and then
only rechecks the cache), trains and tests every seed (densenet121: 42, 21, 84,
then the DRS ensemble), runs the shared evaluator with `--check` and packs
`~/densenet_drs_qcv2_<model>_results.tgz` without images, weights or
checkpoints. Single steps are also available:

```bash
bash -e command_densenet_drs.txt prepare
bash -e command_densenet_drs.txt train densenet121 21     # trains, then tests OAI and MOST
bash -e command_densenet_drs.txt test densenet121 21
bash -e command_densenet_drs.txt test-ensemble densenet121
```

Every train job tests its model on OAI and MOST right after training. The
densenet121 train job that finishes last, when all three seeds have five complete
folds, also tests the DRS ensemble; a lock makes sure only one job runs it.
`test MODEL SEED` and `test-ensemble densenet121` rerun only a test.
Everything goes to `runs/densenet_drs_qcv2/`, with one log per job in `logs/`.
A rerun skips complete folds and verified inference outputs. It stops, and keeps
the files, when a fold or inference output is incomplete or differs, or when
the Git revision changed. Move the named directory aside before retrying.

To repeat the study, put `--run NAME` before the job, for example
`bash -e command_densenet_drs.txt --run densenet_drs_rep2 train antonycnn 42`.
Results, logs and REVISION then go to `runs/NAME/`, while the split, ROI cache
and ImageNet weights are reused from `runs/densenet_drs_qcv2/`, so run `prepare`
once without `--run`.

Elsewhere, use `scripts/methods/densenet_drs.sh` with the paths in environment
variables (`PY`, `DEVICE`, `ROI_DIR`, `OAI_IMAGES`, `OAI_POINTS`, `MOST_ROOT`,
`KNEEOA_OAI_H5`, `KNEEOA_MOST_H5`, `KNEEOA_RUNS`).

### Local debug run

`scripts/methods/densenet_drs_local.sh` runs the same jobs on CPU with the
knees in `data/OAI/V00`: all five folds, 2 epochs, OAI only (no local MOST).
A `--sample` ROI cache keeps only local knees, so each fold trains and validates
on its own local knees. Outputs go to `runs/densenet_drs_local/` with the Mario
layout; reruns skip finished folds and tests.

```bash
bash scripts/methods/densenet_drs_local.sh                    # all jobs in order
bash scripts/methods/densenet_drs_local.sh train antonycnn 42 # or one job per tmux window
SKIP_TESTS=1 bash scripts/methods/densenet_drs_local.sh prepare   # skip the unit tests
python -m kneeoa.methods.densenet_drs.debug --images data/OAI/V00   # local knees per fold
```

Debug outputs skip the full-cohort checks. Never use them for the study.

## Outputs

After both `all` jobs, `runs/densenet_drs_qcv2/` contains:

```text
runs/densenet_drs_qcv2/
├── REVISION                          Git commit of the run; a different commit stops every job
├── logs/                             one log per job (appended on rerun)
│   ├── all-antonycnn.log             prepare, train + test, check, packing
│   └── all-densenet121.log           the same for seeds 42 21 84 and the DRS ensemble
├── locks/<job>.lock                  stops the same job from running twice at once
├── environment/<UTC time>.json       one per Python call: commit, packages, GPU, arguments
├── evaluation_<key>_<time>/          shared evaluator --check of antonycnn or densenet121_drs
├── splits_qc_v2/                     restored shared split: splits.json, cv_folds.json
├── torch_home/                       torchvision ImageNet weights for DenseNet
├── inputs/                           ROI cache from prepare
│   ├── oai/
│   │   ├── roi/<knee ID>.png         8,944 images, 224 x 224 uint8 (7,150 dev + 1,794 test)
│   │   ├── manifest.json             per knee: label, transform, angle, padding, checksum
│   │   ├── summary.json              dataset, counts, manifest SHA256
│   │   ├── review.json               knees worth a visual check
│   │   ├── verified.json             written after a full recheck
│   │   └── failures.json             only if some source files failed
│   └── most/                         same files, one PNG per MOST M00 knee
└── densenet_drs/
    ├── antonycnn/kl/                 AntonyCNN, seed 42
    │   ├── train/
    │   │   ├── fold1/
    │   │   │   ├── settings.json     model, fold, config, split hashes, device
    │   │   │   ├── history.jsonl     per epoch: seconds, lr, train loss/acc, validation acc/F1/QWK
    │   │   │   ├── best.pt           weights of the first best validation accuracy epoch, with identity
    │   │   │   └── complete.json     written last: fold time (seconds), best.pt SHA256
    │   │   └── fold2/ ... fold5/
    │   ├── oai/
    │   │   ├── test_pred_fold{1-5}.npz   ids, true_kl, prob_kl, pred_kl (shared format)
    │   │   ├── metrics.json              per-fold acc, F1, QWK, mean and SD, checkpoints
    │   │   └── completed.json            inputs and file hashes for --skip-complete
    │   └── most/                     same files as oai/
    ├── densenet121/kl/               DenseNet121 seed 42: train/, oai/, most/
    ├── densenet121_seed21/kl/        train/, oai/, most/ (ensemble member)
    ├── densenet121_seed84/kl/        train/, oai/, most/ (ensemble member)
    └── densenet121_drs/kl/           DRS ensemble of seeds 42, 21, 84: oai/, most/ only
```

The shared evaluator reads only `densenet_drs/<key>/kl/{oai,most}/`; Table II
and Figure 5 use `antonycnn` and `densenet121_drs`; `densenet121` is an optional
extra row. The
`train/` layout is method-specific: one folder per fold, as in Tiulpin 2018,
while Ours keeps fold-suffixed files in one folder.

Inference loads only folds with `complete.json`, checks the checkpoint hash,
model, fold and protocol digest, and loads the state dict strictly. Existing
outputs are never overwritten. The whole job folder holds patient data:
keep it in private storage and out of Git.

## Tests

```bash
PYTHONPATH=src python -m unittest tests.test_densenet -v
```

The 15 tests use synthetic data and cover ROI size, orientation and failures,
cache validation, fold and test datasets, training outputs, checkpoint checks
(wrong model, fold, hash or missing file), the logit-sum ensemble and
skipping only verified complete folds and inference.
