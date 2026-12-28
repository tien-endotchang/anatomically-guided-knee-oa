# Tiulpin and Saarakkala (2020)

This implementation adapts [Diagnostics 10, 932](https://doi.org/10.3390/diagnostics10110932)
and the [authors' reference implementation](https://github.com/imedslab/KneeOARSIGrading/tree/fb5ddb7a2ff36dfb7b429a7b2739854d94568003)
to the [shared evaluation](experiments.md). The [upstream terms](../THIRD_PARTY_NOTICES.md#kneeoarsigrading-2020)
exclude commercial use of their code and pretrained models. This comparison
uses separately obtained ImageNet weights and locally trained checkpoints.

## Study design

| Directory | Encoder | Training | Reporting |
|---|---|---|---|
| kl | SE-ResNet-50 | KL only | Table II, Figure 5 |
| joint_a | SE-ResNet-50 | KL and six features | Matched-backbone comparison with KL only |
| joint_b | SE-ResNeXt-50 32x4d | KL and six features | Additional component |
| kl_oarsi | Both joint encoders | Reuses both fits | Tables II and III, Figure 5 |

Each of the five frozen OAI V00 folds trains three networks from ImageNet.
The KL-only task is a study adaptation. The original work trained on multiple visits and
combined ten checkpoints for external inference. Here the two joint models from the
same fold contribute equally to each head's mean logits before softmax. We score
each fold separately on the same OAI and MOST knees. Plain inference uses a center
crop. The two component outputs stay outside the eight-model comparison.
Use the KL scores in `joint_a/{oai,most}/metrics.json` and `kl/{oai,most}/metrics.json`
to compare the two training tasks with the same encoder. The ensemble uses
51,668,762 parameters across two networks. The KL-only model uses 26,049,269.

Use a fresh job directory. Earlier development runs stored a single joint
model under `kl_oarsi` and used different landmarks. Check that each fold in
the current `kl_oarsi` metrics records both component hashes in A, B order.

The fixed split contains 7,150 development and 1,794 test knees. The external
cohort contains 5,376 MOST M00 knees. The shared HDF5 files determine labels,
eligibility and identity. No additional landmark exclusion or MOST fitting occurs.
An external image match requires the HDF5 subject and image stem. Inspect source
failures privately. Do not infer labels from folder names.

## Method

The public reference starts from localized PNGs. For the raw DICOM reconstruction
we center the crop halfway between the femoral and tibial endpoint midpoints
(ROI D). The tibial plateau alone determines rotation. All indices are zero-based.

| Bone | Per knee | Combined left | Combined right |
|---|---|---|---|
| Femur | 12, 24 | 12, 24 | 86, 98 |
| Tibia | 47, 63 | 47, 63 | 121, 137 |

The sampling grid uses both
spacing components in millimetres, preferring ImagerPixelSpacing with PixelSpacing
fallback. MONOCHROME1 is inverted. A single inverse affine samples a horizontal
140 mm square at the finer native spacing. We clip the exposed ROI at its 5th
and 99th percentiles, scale linearly, fill outside pixels with black, bilinearly
resize to 310 square and round to uint8. The reference does not uniquely specify
these landmark indices, border policy or clipping details. The manifest records
the transform, source shape, angle, padding and checksums.

The formal run at `b4eb654` used OpenCV 4.13.0 on Linux. The local reference environment
uses OpenCV 5.1.0. Even with matching version numbers, different builds can
round interpolated pixels differently. Compare the source, landmarks, spacing,
affine transform and clipping limits before comparing decoded pixel values.
The manifest hashes cover the decoded ROI and center crop.
In a 39-knee OAI check, the local and training-host ROIs differed at 166 of
3,747,900 pixels by one gray level. An independent double-precision bilinear
resize reproduced all 39 training-host ROI and center-crop hashes. This sample
does not establish a tolerance for other data. Keep checksum validation strict
and use a fresh job directory when rebuilding inputs in a different environment.

Flip right knees (OAI SIDE 1), preserving anatomical labels. The cache already
contains the full field at 310 pixels. Use three copies of the grayscale channel.
The reference 700-pixel input canvas is unnecessary at this point. The identity
SOLT steps at 310 preserve the sequence of random draws. SOLT 0.1.7 applies
Gaussian noise with probability 0.5 and gain up to 0.3, rotation within 10 degrees,
a random 300 square crop and gamma correction with probability 0.5 in [0.5, 1.5].
For each fold, average channel means and sample standard deviations from serial
augmented training batches of 32 including the last partial batch, with seed 42.
Reuse these six values for all three fits and both evaluation sets.

The pretrainedmodels 0.7.4 encoders use global average pooling, independent
dropout (0.5) and linear classifiers. The model order is KL, OSTL, OSFL, JSNL,
OSTM, OSFM, JSNM. Targets use the named [shared order](output_format.md).
For example, each network's head 1 predicts lateral tibial osteophytes (OSTL)
and head 2 predicts lateral femoral osteophytes (OSFL). Preserve the label names
when combining heads. To reproduce the seeded initialization, construct and
discard the reference wrapper's temporary 2048-to-1 classifier before creating
the grading heads. Only the grading heads and encoder are optimized.
Each task uses mean cross-entropy over valid labels. An entirely missing task
contributes zero. Average over one or seven tasks with equal weights.
Keep knees with -999 auxiliary labels.

Use seed 42, shuffled batches of 32, no replacement or weighting, and drop the
incomplete training batch. Use Adam with weight decay 0.0001. Train heads at
0.01 in epoch 1 with encoder parameters frozen and BN statistics updating.
Add encoder parameters to Adam in epoch 2 at 0.001 for all groups. Use 0.0001
in epochs 3–20. Select the earliest minimum mean validation batch loss
(batch size 128, including the final batch). All inference reloads the same
selected checkpoint per component for both cohorts.

## Running

Use a separate Python 3.11 environment with [these packages](../requirements/tiulpin2020.txt).
Select matching CUDA torch and torchvision builds on the training host. Use the
ImageNet conversions from [SMP ResNet](https://huggingface.co/smp-hub/se_resnet50.imagenet)
and [SMP ResNeXt](https://huggingface.co/smp-hub/se_resnext50_32x4d.imagenet).
Their model cards identify the original Cadene files. The loader checks the
mirror SHA256 values in model.py and requires strict state dictionary loading.
Never initialize formal training with OAI or MOST grading weights.

From the checkout root, use a fresh private JOB directory and a clean checkout.
Set PY to the method interpreter and both H5 variables to the frozen references.

```bash
set -euo pipefail
umask 077
export PY=/path/to/venv/bin/python
export JOB="$PWD/runs/tiulpin2020_scheme_c"
export WEIGHTS="$JOB/weights"
export KNEEOA_OAI_H5=/path/to/oai.h5
export KNEEOA_MOST_H5=/path/to/most.h5
mkdir -p "$WEIGHTS"
for id in se_resnet50 se_resnext50_32x4d; do
    if [[ ! -e "$WEIGHTS/$id.safetensors" ]]; then
        curl -fL --retry 2 "https://huggingface.co/smp-hub/$id.imagenet/resolve/main/model.safetensors" -o "$WEIGHTS/$id.part"
        mv "$WEIGHTS/$id.part" "$WEIGHTS/$id.safetensors"
    fi
done
export OAI_IMAGES=/path/to/V00
export OAI_POINTS=/path/to/V00/bonefinder_pts
export MOST_ROOT=/path/to/MOST
bash scripts/methods/tiulpin2020/run.sh all 2>&1 | tee -a "$JOB/study.log"
```

OAI DICOM stems match subject IDs at the root or one directory below.
MOST_ROOT contains preprocess_Knee_Radiographs and preprocess_Points_Knee_Radiographs
with matching subject, visit and PA view trees. Use the original reference tree.

- `prepare` builds and verifies private caches, preserving failed attempts.
- `gpu` requires those caches. Fold 3 training and validation knees exercise all
  three models, including unfreezing, two LR drops, reload and ensemble inference.
- `study` requires the matching GPU report. Completed model fits are reused after
  integrity checks. Interrupted fits restart at epoch 1. Use a new JOB when
  changing data, code, runtime or workers. Existing caches are validated against
  their manifests. Raw source changes require a fresh JOB.
- `all` runs these stages in sequence. `verify` independently checks 15 training
  records and checkpoints and recomputes metrics from all 40 NPZs.
- `local` uses the available sample OAI images and both frozen H5 files for
  a CPU smoke test under JOB/sample. It never starts the formal study.

Inspect oai_summary.json, most_summary.json, gpu_summary.json and study_summary.json.
Keep all other artifacts private. The shared classification runner reads the two
main configurations from JOB/runs.

### Offline tests

The launcher restores the private split files automatically. For the full test
suite in a fresh checkout, restore them first from the OAI HDF5 file. Use the
same method environment and paths as above.

```bash
(
    set -e
    export PYTHONPATH=src
    export KNEEOA_SPLIT_DIR="$JOB/splits_qc_v2"
    "$PY" -m kneeoa.data.generate_cv_folds --restore --h5 "$KNEEOA_OAI_H5"
    "$PY" -m unittest discover -s tests
)
```

To test just the Tiulpin 2020 code without any private split files, run
`PYTHONPATH=src python -m unittest discover -s tests -p 'test_tiulpin2020*.py'`.

### Mario launcher

Check the lab allocation and current processes before starting. In tmux on
the training host, use a clean checkout and run the following commands.

```bash
nvidia-smi
bash -e command_tiulpin2020.txt
```

With no CUDA_VISIBLE_DEVICES setting, enter the index of an available GPU
allocated to you. The launcher resolves the index to a UUID. If a scheduler
has already assigned one visible GPU, keep that setting. The launcher checks
for active compute processes before starting. This check cannot reserve a GPU.
Wait if allocation is uncertain or the GPU is in use.

The launcher uses the active `python3` or `PY` and your [baseline paths](baselines.md#local-paths). It installs
the extra packages into the private job directory and downloads the two
ImageNet weight files with checksum validation. The first run needs access
to PyPI and Hugging Face. Progress goes to the terminal and
`runs/tiulpin2020_scheme_c/execution.log`. A repeat invocation at the same
revision reuses validated inputs and completed fits, or verifies a finished job.
