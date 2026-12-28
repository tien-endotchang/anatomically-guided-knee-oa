# Tiulpin 2018

The study configuration uses base width 64, 50,000 Adam updates per seed per fold,
batch size 64, learning rate 0.01, weight decay 0.0001, dropout 0.2 and validation
every 500 updates. Use the shared OAI folds and one validation-selected model per seed per fold.
See [Tiulpin et al. 2018](https://doi.org/10.1038/s41598-018-20132-7) and the
[original experiment launcher](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/run_experiments_own.sh).

The [upstream research-use terms and shared augmentation credits](../THIRD_PARTY_NOTICES.md#deepknee-2018)
also apply when reviewing sources for this comparison. We train the study
models locally. No upstream study weights are included.

## One-command study from a Git checkout

Set the [baseline paths](baselines.md#local-paths) and run the generic entry point.

```bash
bash scripts/methods/tiulpin2018/run.sh all
```

This includes split restoration, preprocessing, cache verification, CUDA smoke,
Scheme C and final checks. The default job directory is
`runs/tiulpin2018_scheme_c`. Its `REVISION` records the checkout commit.
Keep the checkout unchanged for the duration of the experiment and any retries.
Use a new `JOB` when changing revisions. For a CPU-only validation smoke, set
`PY`, `KNEEOA_OAI_H5`, `OAI_IMAGES` and `OAI_POINTS` to local paths, choose a
separate `JOB` and replace `all` with `local`.

<details>
<summary>Historical training server</summary>

For a configured GPU server, see the [run instructions and paths](../scripts/methods/tiulpin2018/command.txt).
On the original training server (Mario), the study used `bash -e command_tiulpin2018.txt` from the repository root.
This uses `runs/tiulpin2018_scheme_c_v2/` and appends to `execution.log`.
It uses the single GPU specified by `CUDA_VISIBLE_DEVICES`, or physical GPU 1
by UUID if that variable is unset. Confirm the allocation first.
Keep the checkout at a fixed commit during the run.

</details>

The following sections describe the individual steps for manual runs.

## Environment and paths

Run in Bash from the repository root. The example paths follow the research server
layout. Use a new private output directory. The historical PNG folders are shared
with Tiulpin 2020 and are read only during inventory.

```bash
python3.11 -m venv .venv-tiulpin2018
source .venv-tiulpin2018/bin/activate
python -m pip install -r requirements/tiulpin2018.txt
OAI=/path/to/oai
MOST=/path/to/most
export KNEEOA_MOST_H5=/path/to/most.h5
export KNEEOA_OAI_H5=/path/to/oai.h5
OUT="$PWD/runs/tiulpin2018/inputs_v1"
RUN=scripts/methods/tiulpin2018.sh
PYTHONPATH=src python -m kneeoa.data.generate_cv_folds --restore
```

The split restore uses the existing validated local manifests when available.
On a fresh checkout it expands the shared split index using the OAI HDF5.
Compressed DICOMs may require an additional transfer-syntax decoder in the environment.

## Inspect existing inputs

```bash
bash "$RUN" inventory oai --images "$OAI/preprocess_Knee_Radiographs_Tiulpin_png" \
  --points "$OAI/V00/bonefinder_pts" --out "$OUT/inventory_oai"
bash "$RUN" inventory most --images "$MOST/preprocess_Knee_Radiographs_Tiulpin_png" \
  --out "$OUT/inventory_most"
```

Inventory checks grade folders 0–4 and other, image shape and dtype, duplicate,
missing and unexpected IDs and folder-label disagreements. It cannot establish
anatomical laterality from the PNG alone. For OAI, omit --images to inspect just
landmarks. The aggregate report is summary.json. Keep review.json private.

## Generate and verify

```bash
bash "$RUN" prepare oai --images "$OAI/V00" --points "$OAI/V00/bonefinder_pts" --out "$OUT/oai"
bash "$RUN" verify oai --out "$OUT/oai"

bash "$RUN" prepare most --images "$MOST/preprocess_Knee_Radiographs" \
  --points "$MOST/preprocess_Points_Knee_Radiographs" --out "$OUT/most"
bash "$RUN" verify most --out "$OUT/most"
```

OAI uses the 8,944 frozen knee IDs and their KL targets, including 7,150 development
and 1,794 test knees. Place bilateral DICOMs named ID.dcm in the image root or one
level below. Accept ID.pts (148 points, L then R) or ID_L.pts and ID_R.pts (74 each).
When both representations exist they must agree.

MOST uses the original reference H5 and preprocessed images, with 5,376 knees
from 2,731 participants. Use the existing landmarks and cleaned DICOMs.
Do not use the newly extracted radiographs in zip_folders. Match each visit
folder's first five characters to MOSTID and its subject subfolder to the H5 image
stem. Use the PA10, PA05, PA15 priority from Ours. Ambiguous matches fail.
The H5 does not store the original view for each subject. This reconstruction assumes
the same source tree and cannot prove that the original DICOM bytes were identical.

Each prepare run requires an unused output directory. Failures leave diagnostics in
failures.json when available. Use a new directory after fixing inputs.
For a local OAI subset add --sample to both prepare and verify. Sample caches fail
full verification. Never use sample data for the study.

## Processing and controls

* Normalize the bilateral radiograph after MONOCHROME1 inversion when applicable.
  Clip at percentiles 5 and 99. Use ImagerPixelSpacing with PixelSpacing fallback.
* Adapt localization to the center of each BoneFinder bounding box. Crop a nominal
  140 mm square using row and column spacing and zero padding at the image boundary.
  Follow the [released image processor](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/Dataset/xray_processor.py)
  for cubic resizing to 350 × 350 and rescaling to uint16. Mirror left knees once.
* Convert to uint8 and center-crop to 300 × 300 for evaluation. In this frame take
  rows [100,228) and columns [0,128) and [172,300). Mirror the second patch.
  The full-image training transform takes a seeded Python random.Random instance.
  It uses brightness, contrast, rotation, gamma and jitter in the released order.
  The [gamma implementation](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/augmentation.py)
  samples 0.5 + 2.5 × U[0,1). Per-fold normalization belongs to training.
* Keep roi/, manifest.json, review.json and any diagnostics private. The manifest
  stores original image geometry, half-open crop bounds, padding (left, top, right,
  bottom), flip and pixel checksums for later saliency projection. Verify rechecks
  the exact cohort, labels, ROI files and deterministic pair hashes. It detects cache
  changes, without re-reading source DICOMs.
* OAI follows the [reviewed QC v2 split](experiments.md#landmark-quality-control).
  The flags reversed_x and overlap_x describe the horizontal extent of both
  landmark sets. The extractor preserves the recorded side and all eligible
  knees. MOST uses the original external cohort without further exclusions.
  verified.json records file checks and cannot establish anatomical accuracy.

## Scheme C — paired single and ensemble runs

After preparing both caches, run the following once. It includes inference and
Grad-CAM. The standalone seed-42 commands below are unnecessary for this run.

```bash
bash "$RUN" scheme-c --inputs "$OUT" --device cuda --workers 2
```

Use a fresh run root. Each of the five frozen OAI folds has three independent
BW64 fits, in order 21, 42, 84. Each has its own bootstrap pool, augmentation,
initialization, optimizer and full-precision validation QWK selection. All
three use the same fold-only normalization estimated with seed 42, so that
the result is independent of which process first creates a normalization file.
No MOST or OAI test data enter fitting or selection.

* Single uses the seed 42 checkpoint of this same trio.
* Ensemble follows [DeepKnee prediction](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/predict.py)
  with softmax of the sum of the three logits. There is no averaging across folds.
* For both datasets, single Grad-CAM targets the single predicted KL. Ensemble
  Grad-CAM uses the predicted class of the summed logits for all three networks.
  Each network supplies its own activations and gradients. Average the three
  post-ReLU maps separately per branch before projection and joint normalization.
  Both variants use the same test knees, order, and training-fold statistics.

Under `$KNEEOA_RUNS/scheme_c` (default `runs/scheme_c`), foldN/seedS holds each
checkpoint and its logs. foldN/outputs contains per-dataset IDs, raw logits
[N, 3, 5] in seed order, and raw maps. Repeating the command after interruption
checks completed seeds and fold outputs and skips them. A partial fit restarts
at epoch 1. Preserve the same inputs, code, environment and worker count. Do
not start two jobs in the same output tree.

The results/single and results/ensemble directories each contain a standalone
tiulpin2018/kl run. Each includes oai and most prediction directories plus
gradcam_oai and gradcam_most with foldN.npz. Preserve the ROI manifests for
source projection. Use separate report roots to keep the variants distinct.

```bash
for variant in single ensemble; do
    PY=.venv-evaluation/bin/python bash scripts/evaluation/classification.sh \
        --runs "${KNEEOA_RUNS:-runs}/scheme_c/results/$variant" \
        --models tiulpin2018/kl --check --out "runs/evaluation/tiulpin2018_$variant"
done
```

The five-fold CPU sanity test uses a verified sample cache with all grades in
each training fold, nonempty validation sets and held-out knees. It performs
two updates per seed and writes only under scheme_c_smoke.

```bash
bash "$RUN" scheme-c --smoke --inputs runs/tiulpin2018/review27/sample20 --device cpu --workers 0
```

## Standalone seed 42 reproduction

After verifying the OAI inputs, run from the
repository root with the variables above. Training and OAI inference can proceed
independently of MOST preparation.

```bash
bash "$RUN" train --inputs "$OUT" --device cuda --workers 4
bash "$RUN" test-oai --inputs "$OUT" --device cuda --workers 4
bash "$RUN" test-most --inputs "$OUT" --device cuda --workers 4

PY=.venv-evaluation/bin/python bash scripts/evaluation/classification.sh \
  --models tiulpin2018/kl --check --out runs/evaluation/tiulpin2018
```

With both caches ready, use `all` in place of the three method commands.
For separate jobs run `train --fold N` for each N from 1 to 5. Inference requires
all five completed folds and the original OAI ROI cache, including for MOST.
Outputs go under `$KNEEOA_RUNS/tiulpin2018/kl` (default `runs/tiulpin2018/kl`).
Use a fresh runs root for a new experiment. Existing destinations are protected.
Keep the worker count fixed across reproductions because it affects augmentation RNG.

The [released model](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/model.py)
uses the same branch twice, including its batch normalization. Each branch
produces 256 × 10 × 10 maps before pooling. Call the model with
`return_maps=True` to get logits and both maps for later CAM analysis.
A single BW64 network has 595,077 trainable parameters.

The standalone run uses five patient-grouped OAI folds with seed 42. Each fold uses the following procedure.

1. Follow the [released training loop](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/train.py)
   for normalization. Draw floor(N/5) knees per grade with replacement from the
   N training knees and shuffle. Average the batch means and sample standard
   deviations of the first center-cropped patch scaled to [0, 1]. Upstream reads
   the first patch twice. Save these scalars per fold and apply to both patches.
2. Draw 15 × floor(N/5) samples per grade with replacement. Reuse this seeded
   pool and take the first 32,000 positions of a fresh random permutation per
   epoch. Train with cross-entropy and constant-rate Adam for 100 epochs.
3. Select the highest full-precision validation QWK starting with epoch 1,
   retaining the earliest tie. This differs from upstream's rounded selection.
   Each train/foldN directory contains settings, epoch history, best.pt and a
   completion record. Test inference checks the file hash, split, fold, training
   manifest and configuration. Both test sets reuse the same weights and stats.
4. Score each fold separately on the entire held-out cohort. See the
   [prediction format](output_format.md) for NPZ and metrics.json details.

## Local smoke test

For the 14-subject sample only, point --inputs directly at the OAI sample cache.
The command uses fold 3, two updates of four knees each, validation, checkpoint
reload and OAI prediction. The separate smoke directory cannot supply study weights.

```bash
bash "$RUN" smoke --inputs runs/tiulpin2018/smoke14 --device cpu --workers 0
```

## Standalone Grad-CAM on the OAI test set

Use the same ROI cache, run root and device as OAI inference. This step reads
the five completed checkpoints and their saved OAI predictions. It does not
train a model or change classification results.

```bash
bash "$RUN" gradcam --inputs "$OUT" --device cuda --workers 2
```

For a local check after the smoke command above, use
`bash "$RUN" gradcam --smoke --inputs runs/tiulpin2018/smoke14 --device cpu`.
Smoke maps are for geometry checks only.

Each fold explains its own predicted KL logit. The two last convolutional
activations after ReLU are taken from the same forward pass. Spatially average
the gradients per channel, sum the weighted channels per branch, then apply ReLU.
The Python function `gradcam(model.eval(), pair, targets)` accepts a vector of
KL classes for experiments requiring a fixed class under input perturbations.
Inputs use the fold's normalization. Keep gradients enabled outside inference mode.

The [original mapping](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/produce_gradcam.py)
uses the gradient of the pooled vector. Differentiating before the 10 × 10
average pool scales both maps by 1/100, which cancels during joint normalization.
We use each fold's own activations. The upstream ensemble routine uses network 1
for feature extraction for all three gradient sets.

Private outputs are in `tiulpin2018/kl/gradcam_oai/` under the run root.
Each foldN.npz stores aligned Unicode ids, target_kl and raw post-ReLU maps
of shape N × 2 × 10 × 10. The summary records the OAI manifest digest, fold
statistics, checkpoint hashes and zero-map counts. Generation checks the class
and probabilities against the saved predictions. Retain the verified manifest
with the maps for projection.

```python
import json
from pathlib import Path
import numpy as np
from kneeoa.methods.tiulpin2018.gradcam import roi_heatmap, source_heatmap

rows = json.loads(Path("runs/tiulpin2018/inputs_v1/oai/manifest.json").read_text())
with np.load("runs/tiulpin2018/kl/gradcam_oai/fold1.npz", allow_pickle=False) as fold:
    key, maps = fold["ids"][0], fold["maps"][0]
    canonical = roi_heatmap(maps)
    original = source_heatmap(maps, rows[key])
```

The second patch is unmirrored. Linear interpolation reproduces the upstream
OpenCV call's effective default on the reference installation. Both patches
share one peak scale. A zero map remains zero. For statistics use the default
untapered projection without Gaussian smoothing. For display, pass
`edge_taper=True` to either function to apply the original 7-pixel edge
taper, then apply Gaussian smoothing in source coordinates. Compute coverage
from projected ones before smoothing, independently of the CAM values.
The canonical map includes the center-crop offset. Source projection undoes
the left-knee flip, resizes to the stored crop bounds, clips off padding and
places the result in the original bilateral pixel frame.
