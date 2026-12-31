# HCGN baseline

We used the [reference implementation](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc88665a409ca3c0b428a351c8081856b9b184)
of HCGN by Yang et al. (IEEE MedAI 2024). We chose ConvNeXt-Tiny with
384 × 384 inputs because it had the highest accuracy in the original study
([Table III of the preprint](https://easychair.org/publications/preprint/R5Gh/download)).

In our [grading comparison](experiments.md#single-models-and-ensembles),
HCGN predicts KL grades only. We trained one network per fold with seed 42.
Each network has 32,177,573 grading parameters (Table II).

## Restore the study files

We omitted three HCGN source files from the public checkout because we
found no repository-wide license at the authors' revision. Read the
[HCGN source notice](../THIRD_PARTY_NOTICES.md#hcgn)
before obtaining these files from the authors.

Run the commands from the repository root with a Python 3.11 environment
active. If you already restored the files for the full CPU check, go
directly to [verification](#verify-the-files).

Choose **one** of the following options.

**Download from GitHub.** The [setup tool](../tools/setup_hcgn.py)
fetches the three files from the authors' revision `32bc886`.

```bash
python3 tools/setup_hcgn.py --download
```

**Use a local copy.** Replace `/path/to/HCGN` with the root of the authors'
repository at the same revision. It must contain `HCGN.py`,
`convnext_fcn.py` and `gcn_lib/torch_edge.py` with LF line endings.

```bash
python3 tools/setup_hcgn.py --source "/path/to/HCGN"
```

### Verify the files

Check the restored files offline.

```bash
python3 tools/setup_hcgn.py --check
```

A successful check prints the full upstream commit ID.

```text
Verified 3 study files for HCGN 32bc88665a409ca3c0b428a351c8081856b9b184.
```

The tool verifies the SHA-256 digests of all three inputs, applies the
study's packaging changes in memory and checks all three outputs against
the digests from our [training revision `510be6e`](training-revisions.md#training-records-for-the-reported-results)
before writing any files. We adjusted source notes and imports and removed
unused model factories and attention pooling. The active layers are unchanged.

If a file is missing, repeat the restoration command. An intact installation
skips downloads. If a file differs, the tool stops without overwriting it.
Preserve any local edits and check the source revision before retrying
in a clean checkout.

## Tests

After restoration, you can run the HCGN tests in the
[HCGN or publication environment](environments.md#environments-by-task). They use synthetic
inputs and random weights on CPU. You can restore the files and run these
tests without study data or pretrained weights.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_hcgn*.py' -v
```

## Running

Complete [step 2 of the reproduction guide](reproduction.md#2-prepare-the-cohorts-and-restore-the-oai-split)
and [restore the source files](#restore-the-study-files) in the same checkout.
Activate the environment with the [HCGN dependencies](../requirements/hcgn.txt)
and [CUDA builds of PyTorch and torchvision](environments.md#training-with-cuda).
Set the [baseline paths](baselines.md#local-paths), then
[check the active environment](baselines.md#check-the-active-environment)
to set `PY` and `DEVICE` and verify the inputs and GPU.

### Pretrained weights

The first training run uses PyTorch Hub to download the ImageNet-22K
ConvNeXt-Tiny weights unless they are already cached. On a server without
internet access, make sure `convnext_tiny_22k_224.pth` is in the PyTorch Hub
checkpoint cache before training. The `224` in the filename refers to
pretraining. We used 384 × 384 crops for HCGN training and evaluation.

### Prepare, train and evaluate

Run the three [launcher](../scripts/methods/hcgn.sh) stages in order.
Keep the HCGN crop cache separate from the 224 × 224 DenseNet121 cache.

```bash
(
  set -eu
  "$PY" tools/setup_hcgn.py --check
  export ROI_DIR="${KNEEOA_RUNS:?Set the baseline paths first}/roi/hcgn"
  bash scripts/methods/hcgn.sh prepare
  bash scripts/methods/hcgn.sh train
  bash scripts/methods/hcgn.sh test
)
```

1. `prepare` restores the shared OAI split and builds the OAI and MOST
   crop caches under `$ROI_DIR/oai` and `$ROI_DIR/most`.
2. `train` fits five networks on OAI and saves one checkpoint per fold.
3. `test` evaluates each checkpoint on the held-out OAI knees and then on MOST.

Repeat the interrupted `train` or `test` command with the same settings.
Training skips verified folds and restarts an unfinished fold at epoch 1.
Testing reuses complete cohorts. If interrupted on MOST, for example,
the launcher checks the OAI outputs and reruns all five MOST folds.
New attempts write to `.partial-*` directories until verification succeeds.
Preserve any older incomplete output at a final path separately before retrying.

## Outputs

The launcher writes results to `$KNEEOA_RUNS/hcgn/kl`. With the
[example layout](baselines.md#connect-the-outputs-to-the-study), keep
`"hcgn": "baselines/hcgn/kl"` in `experiment.json`. The path is relative
to that file. Shell variables do not expand in JSON.

```text
hcgn/kl/
├── train/
│   ├── fold1/
│   │   ├── best.pt
│   │   ├── settings.json
│   │   ├── history.jsonl
│   │   └── complete.json
│   └── fold2/ … fold5/   (same files as fold1/)
├── oai/
│   ├── test_pred_fold1.npz … test_pred_fold5.npz
│   ├── metrics.json
│   └── completed.json
└── most/                 (same files as oai/)
```

For each cohort, `metrics.json` contains the per-fold metrics and their
five-fold summary. Multiply each mean under `summary.kl` by 100 to compare
with our Table II results below. Independent training runs can differ.

| Cohort | Test knees | Accuracy (%) | Weighted F1 (%) | QWK × 100 |
| --- | ---: | ---: | ---: | ---: |
| OAI | 1,794 | 68.82 | 67.05 | 82.96 |
| MOST | 5,376 | 67.77 | 67.20 | 86.71 |

<details>
<summary>Check HCGN scores without loading checkpoints</summary>

To [recompute the metrics](experiments.md#individual-model-checks) from
the [saved predictions](output_format.md#verify-saved-metrics), activate
the [evaluation environment](environments.md#environments-by-task) and keep `KNEEOA_RUNS` set.
Choose a new report directory for each check.

```bash
(
  set -eu
  export PY="$(command -v python3)"
  bash scripts/evaluation/classification.sh \
    --runs "${KNEEOA_RUNS:?Set the baseline paths first}" --models hcgn/kl \
    --check --out "$KNEEOA_RUNS/hcgn-check-01"
)
```

For each cohort, expect `max_absolute_error` of at most `1e-12` against
your own `metrics.json`. The report directory includes `table_ii.csv`
with the scores on the manuscript's scale.

</details>

For the full study, continue with the
[other baselines](baselines.md#run-the-four-baseline-studies).

## Study design

We used the same five [participant-level OAI folds](experiments.md#cohorts)
as the other models. In each fold, we retained the first checkpoint with
the highest validation accuracy. We used neither the held-out OAI knees
nor MOST for training or checkpoint selection.

## Method

### Input

We used BoneFinder landmarks to extract a 140 × 140 mm crop aligned with
the tibial plateau, following the [DenseNet121 crop geometry](densenet_drs.md#input).
We resized each crop to 384 × 384 pixels without mirroring either knee.
We replicated the grayscale image across three channels and normalized
each channel using the authors' constants (mean 0.6613, SD 0.2123).

### Model

The ConvNeXt-Tiny backbone has four stages. The first three include a
graph attention module with one head and `k = 1`. The classifier uses
global average pooling, layer normalization and a two-layer MLP.

<details>
<summary>Graph operations in the reference implementation</summary>

The paper describes channels as graph nodes. The reference implementation
passes spatial locations as nodes to `GATConv`. It computes nearest-neighbor
indices along the channel dimension of a reshaped feature map and reshapes
the output without a transpose. We retained these operations.

For the synthetic input in our [graph layer test](../tests/test_hcgn.py),
the first graph convolution with `k = 1` produced the same output with
the computed edges as with self-loops alone. Ties in neighbor distances
can produce other edges.

</details>

### Training

We trained each fold for 140 epochs with shuffled batches of eight,
dropping the last incomplete training batch. This gave 99,960 to 100,100
optimization steps per fold, close to the 100,000 iterations in the paper.

We used SGD with Nesterov momentum 0.9, weight decay 0.001 and cross-entropy
with label smoothing 0.1. The initial learning rates were 0.0001 for the
backbone and 0.001 for the other layers. We monitored validation accuracy
after each epoch and used `ReduceLROnPlateau` with a patience of 10 epochs
and a reduction factor of 0.1.

During training, we applied color jitter (brightness and saturation 0.33),
a horizontal flip (probability 0.5) and a random affine transform (rotation
within 10 degrees, scale 0.9 to 1.1) in that order.

<details>
<summary>Differences from the original study</summary>

| Item | Original paper or code | Our study |
| --- | --- | --- |
| Split | Random 80/20 split | Shared participant-level OAI folds and a fixed test set |
| Localization | YOLOv7 boxes enlarged by a factor of 1.4 | BoneFinder landmarks shared by all models, with a 140 mm crop for HCGN |
| Checkpoint selection | Highest test accuracy in the reference code | Highest validation accuracy in each fold |
| Learning rate schedule | Test accuracy every 50 steps in the code, with a patience of 150 evaluations | Validation accuracy every epoch, with a patience of 10 epochs |
| Training length | 100,000 iterations in the paper, 500,000 in the example command | 140 epochs to approximate the paper's training length |
| Vertical flip | Described in the paper, absent from the reference training transforms | Horizontal flips only, following the code |
| Batch size | The paper reports eight images. The example uses eight per GPU on two GPUs. | Eight images on one GPU |

</details>

### Inference

HCGN's graph layer normalization depends on batch composition even during
inference. We used a batch size of eight without shuffling. The
[dataset loader](../src/kneeoa/methods/hcgn/dataset.py) follows the shared
split's `test_ids` order on OAI and sorts knee IDs on MOST. The
[inference code](../src/kneeoa/methods/hcgn/inference_k_fold.py) keeps the
last incomplete batch. Changing the batch size or image order can change
predictions even with the same checkpoint.

We calculated [grading metrics](experiments.md#evaluation-metrics) separately
in each fold and report the mean and population standard deviation over
the five folds.
