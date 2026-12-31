# AntonyCNN, DenseNet121 and DenseNet121-DRS

We adapted the AntonyCNN and DenseNet121 implementations from
Mikhaylichenko and Demyanenko's [AIST 2020 paper](https://link.springer.com/chapter/10.1007/978-3-030-71214-3_13)
(published in 2021). We chose DenseNet121 for the single model to match
the backbone in their [three-seed ensemble](https://github.com/almikh/grading-knee-oa-using-densenets/blob/1e410c9b00d2929720dc9b2665858f1dadabea2f/test_ensemble.ipynb)
(DenseNet121-DRS). All three configurations predict KL grades only.

## Study design

Each of the five [participant-level OAI folds](experiments.md#cohorts)
uses one AntonyCNN and three DenseNet121 networks. The seed-42 DenseNet121
serves as both the single model and a member of the ensemble. Training
the other two members adds two runs per fold, for **20 training runs** in total.

| Table II configuration | Initialization | Seeds per fold | Training runs across five folds |
| --- | --- | --- | ---: |
| AntonyCNN | From scratch | 42 | 5 |
| DenseNet121 | ImageNet-1K | 42 | 5 |
| DenseNet121-DRS | ImageNet-1K | 42, 21, 84 | 10 additional |

Table II and Figure S1 include all three configurations. Figure 5 shows
the two single models on OAI.

## Tests

The [model definitions](../src/kneeoa/methods/densenet_drs/custom_models.py)
are included in this checkout. From the repository root, use Python 3.11
in the [DenseNet or publication environment](environments.md#environments-by-task). These CPU
tests use synthetic inputs to check crop preparation, fold assignments,
offline checkpoint loading and logit summation. They compare single-model
and ensemble predictions before and after reloading the weights and reject
incomplete checkpoints.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_densenet.py' -v
```

## Running

Complete [step 2 of the reproduction guide](reproduction.md#2-prepare-the-cohorts-and-restore-the-oai-split).
Activate the environment with the [DenseNet dependencies](../requirements/densenet-drs.txt)
and [CUDA builds of PyTorch and torchvision](environments.md#training-with-cuda).
Set the [baseline paths](baselines.md#local-paths), then
[check the active environment](baselines.md#check-the-active-environment)
to set `PY` and `DEVICE` and verify the inputs and GPU.

### Pretrained weights

Training each DenseNet121 member starts from torchvision's ImageNet-1K
weights (`densenet121-a639ec97.pth`). On each training node, allow the
first download or place this file in the PyTorch Hub checkpoint cache.

For inference, both DenseNet121 and DenseNet121-DRS load the complete
selected fold checkpoints directly. An offline evaluation node needs the
trained checkpoints, completion records, split and ROI cache. It can run
without the ImageNet file. AntonyCNN uses no pretrained weights.

### Prepare, train and evaluate

Run the [launcher](../scripts/methods/densenet_drs.sh) from the repository
root. All three configurations share one 224 × 224 crop cache per cohort.
Keep these caches separate from HCGN's 384 × 384 crops.

```bash
(
  set -eu
  export ROI_DIR="${KNEEOA_RUNS:?Set the baseline paths first}/roi/dense"
  runner=scripts/methods/densenet_drs.sh

  bash "$runner" prepare

  bash "$runner" train antonycnn 42
  bash "$runner" test antonycnn 42

  for seed in 42 21 84; do
    bash "$runner" train densenet121 "$seed"
    bash "$runner" test densenet121 "$seed"
  done

  bash "$runner" test-ensemble densenet121
)
```

1. `prepare` restores the shared OAI split and builds the OAI and MOST
   crop caches under `$ROI_DIR/oai` and `$ROI_DIR/most`.
2. Each `train` call fits one network per OAI fold for the specified seed.
   Each `test` call evaluates all five checkpoints on both cohorts.
3. `test-ensemble densenet121` loads the three checkpoints for each fold
   and evaluates DenseNet121-DRS on both cohorts. It needs all 15 DenseNet121
   checkpoints and performs no additional training.

Repeat the interrupted command with the same model, seeds and settings.
Training reuses verified folds and restarts an unfinished fold at epoch 1.
Both `test` and `test-ensemble` reuse complete cohorts and repeat all five
folds for an interrupted cohort. New attempts write to `.partial-*`
directories until verification succeeds. Preserve any older incomplete
output at a final path separately before retrying.

## Outputs

All paths below are relative to `$KNEEOA_RUNS/densenet_drs/`. With the
[example layout](baselines.md#connect-the-outputs-to-the-study), keep the
existing `antony`, `dense` and `drs` paths in `experiment.json`. The launcher
locates the other two seeds automatically.

| Directory | Configuration | JSON key | Contents |
| --- | --- | --- | --- |
| `antonycnn/kl/` | AntonyCNN, seed 42 | `antony` | Training records, checkpoints and predictions |
| `densenet121/kl/` | DenseNet121, seed 42 | `dense` | Training records, checkpoints and predictions |
| `densenet121_seed21/kl/` | DenseNet121, seed 21 | — | Training records, checkpoints and predictions |
| `densenet121_seed84/kl/` | DenseNet121, seed 84 | — | Training records, checkpoints and predictions |
| `densenet121_drs/kl/` | DenseNet121-DRS | `drs` | Ensemble predictions |

Each trained network has a `train/foldN/` directory with `best.pt`,
`settings.json`, `history.jsonl` and `complete.json`. In all five directories
above, `oai/` and `most/` each contain five [prediction files](output_format.md#check-one-fold)
(`test_pred_fold1.npz` through `test_pred_fold5.npz`), `metrics.json` and
`completed.json`.

Of the **50 prediction files**, 30 supply the three configurations in
Table II. The other 20 contain the individual predictions for seeds 21
and 84. Keep these files to check the ensemble members separately.

### Check the three configurations

The table gives the five-fold means from our study. Independent training
runs can differ. Multiply each mean under `summary.kl` in `metrics.json`
by 100 to compare it with Table II.

| Model | Cohort | Test knees | Accuracy (%) | Weighted F1 (%) | QWK × 100 |
| --- | --- | ---: | ---: | ---: | ---: |
| AntonyCNN | OAI | 1,794 | 63.46 | 59.02 | 74.80 |
| DenseNet121 | OAI | 1,794 | 66.18 | 63.44 | 79.91 |
| DenseNet121-DRS | OAI | 1,794 | 68.06 | 65.01 | 81.35 |
| AntonyCNN | MOST | 5,376 | 67.87 | 64.13 | 85.85 |
| DenseNet121 | MOST | 5,376 | 65.36 | 63.78 | 84.25 |
| DenseNet121-DRS | MOST | 5,376 | 67.97 | 65.95 | 86.05 |

<details>
<summary>Recompute scores for just these three configurations</summary>

Activate the [evaluation environment](environments.md#environments-by-task) and keep
`KNEEOA_RUNS` set. Choose a fresh report directory for each check.
The [scoring script](experiments.md#individual-model-checks) reads saved
predictions without loading checkpoints.

```bash
(
  set -eu
  export PY="$(command -v python3)"
  bash scripts/evaluation/classification.sh \
    --runs "${KNEEOA_RUNS:?Set the baseline paths first}" \
    --models densenet_drs/antonycnn/kl \
             densenet_drs/densenet121/kl \
             densenet_drs/densenet121_drs/kl \
    --check --out "$KNEEOA_RUNS/densenet-check-01"
)
```

Expect six comparisons, one per model and cohort, with
`max_absolute_error` at most `1e-12` against your own `metrics.json` files.
The report directory includes `table_ii.csv` with the scores on the
manuscript's scale.

</details>

For the full study, continue with the
[other baselines](baselines.md#run-the-four-baseline-studies).

## Method

### Input

We used the same BoneFinder landmarks as the other grading models.
Following the [Tiulpin 2020 crop geometry](tiulpin2020.md#knee-localization), we
centered a 140 × 140 mm square at the mean coordinates of landmarks 12,
24, 47 and 63 and aligned it with the tibial plateau. We used
`ImagerPixelSpacing` when valid and `PixelSpacing` otherwise.

We inverted MONOCHROME1 radiographs before cropping, then clipped
intensities in each crop at the 5th and 99th percentiles. We resized
each crop to 224 × 224 pixels using bilinear interpolation without
mirroring either knee. We replicated the grayscale image across three
channels and normalized each channel with mean 0.5 and SD 0.5.

### Training

We trained both architectures for 75 epochs with cross-entropy and Adam,
using an initial learning rate of 0.001 and weight decay of 0.0001. We
multiplied the learning rate by 0.95 every five epochs. We shuffled the
training data, used batches of 64 and dropped the final incomplete
training batch.

During training, we applied color jitter (brightness and saturation 0.33),
a horizontal flip (probability 0.5) and a random affine transform
(rotation within 10 degrees, scale 0.9 to 1.1) in random order.
We used no random augmentation for validation or testing. In each fold,
we retained the first checkpoint with the highest validation accuracy.

<details>
<summary>Adaptations to the reference implementation</summary>

| Setting | [Authors' training notebook](https://github.com/almikh/grading-knee-oa-using-densenets/blob/1e410c9b00d2929720dc9b2665858f1dadabea2f/train.ipynb) | Our study |
| --- | --- | --- |
| Input | Preprocessed 224 × 224 knee crops | Shared BoneFinder landmarks and 140 mm crops resized to 224 × 224 |
| Training and validation split | Stratified split of individual images | Five shared participant-level OAI folds |
| Optimizer | Adam | Adam for both architectures |
| Validation | Training transforms applied, final incomplete batch dropped | No random augmentation, all validation knees retained |
| Augmentation order | Fixed | Random |

</details>

### Inference

Within each fold, we evaluated the seed-42 AntonyCNN and DenseNet121
networks individually. For DenseNet121-DRS, we summed the logits of the
three DenseNet121 networks from that fold (seeds 42, 21 and 84) and then
applied softmax.

We evaluated each fold on the same 1,794 held-out OAI knees and 5,376
MOST knees without further training. We calculated [accuracy, weighted
F1 and quadratic weighted kappa](experiments.md#evaluation-metrics)
separately for each fold and report the mean and population standard
deviation across the five folds.
