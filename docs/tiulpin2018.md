# Tiulpin 2018

[Tiulpin et al. (2018)](https://doi.org/10.1038/s41598-018-20132-7)
trained their KL grading model on MOST and tested it on OAI. For Table II,
we trained the shared-weight CNN from scratch on the same five OAI folds
as the other models and evaluated it on the held-out OAI and MOST cohorts.
We used a base width of 64 and replaced the original support vector machine
localizer with BoneFinder.

In each fold, the seed-42 network serves as both the single model and
one of three ensemble members. **15 training runs** cover both Table II
configurations. The [attribution analysis](#attribution-analysis) uses
the ensemble on OAI.

## Before training

1. Complete [steps 1–2 of the study](reproduction.md#1-configure-the-study).
   In the example layout, set `scheme` to `baselines/t18/runs/scheme_c`
   in `experiment.json` **before** running `prepare`.
2. From the root of a clean Git checkout, set the [baseline paths](baselines.md#local-paths).
   The launcher reads cohort membership and reference grades from the HDF5
   files. It also needs the original radiographs and BoneFinder landmarks
   from both cohorts to extract its own inputs.
3. Activate a Python 3.11 environment with the [Tiulpin 2018 requirements](../requirements/tiulpin2018.txt).
   [Check the active interpreter, paths and GPU](baselines.md#check-the-active-environment).
   Training requires one visible CUDA GPU. The launcher records the Git
   commit. A downloaded ZIP lacks the required Git history.

The launcher needs no pretrained weights or separate DeepKnee checkout.
See the [original experiments](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/run_experiments_own.sh)
and [third-party notices](../THIRD_PARTY_NOTICES.md#deepknee-2018) for
the upstream implementation, research-use terms and credits.

## Train and evaluate

Run the [launcher](../scripts/methods/tiulpin2018/run.sh) from the repository
root in Bash. Start with a new private job directory. The parentheses keep
the job settings local to this command.

```bash
(
  set -eu
  export JOB="${KNEEOA_RUNS:?Set the baseline paths first}/t18"
  export WORKERS=2
  bash scripts/methods/tiulpin2018/run.sh all
)
```

The launcher records the checkout commit in `$JOB/REVISION` and checks
it on subsequent runs. It restores the participant-level OAI split, prepares the knee
crops for both cohorts, checks the caches and runs a short CUDA test. It trains three
networks per fold, evaluates both configurations on both cohorts and
verifies the results. On success it prints the path to
`$KNEEOA_RUNS/t18/study_summary.json`.

If interrupted, rerun the same command with the same checkout, inputs,
environment and worker count. Within each fold, the launcher verifies
each completed seed and reuses its checkpoint. An unfinished seed restarts
at epoch 1. Keep any `.partial-*` directories for inspection. Once the final
`results/` directory exists, `all` runs the verification step only.

## Single model and ensemble

Within a fold, all three networks used the same training and validation
knees. The seeds controlled initialization, class-balanced sampling and
augmentation. All three networks shared the fold's training statistics
estimated with seed 42.

| Table II configuration | Seeds per fold | KL probabilities | Grading parameters |
| --- | --- | --- | ---: |
| Single model | 42 | Softmax of the seed-42 logits | 595,077 |
| Ensemble | 21, 42, 84 | Softmax of the [sum of all three logit vectors](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/predict.py) | 1,785,231 |

Each fold used the same 1,794 OAI test knees and 5,376 MOST knees.
We calculated accuracy, weighted F1 and quadratic weighted kappa (QWK)
separately for each fold and cohort. Table II reports the mean and
population SD across the five folds.

## Outputs and verification

Keep the entire job directory private. The 15 checkpoints support both
grading and attribution. Each configuration has ten [grading prediction files](output_format.md#check-one-fold)
(five folds × two cohorts), for 20 in total. The main paths are relative to
`$KNEEOA_RUNS`.

```text
t18/
├── REVISION
├── study_summary.json
├── splits_qc_v2/
├── inputs/
│   ├── oai/
│   └── most/
└── runs/scheme_c/
    ├── fold1/
    │   ├── seed21/best.pt
    │   ├── seed42/best.pt
    │   ├── seed84/best.pt
    │   └── outputs/
    ├── fold2/ … fold5/
    └── results/
        ├── single/tiulpin2018/kl/
        └── ensemble/tiulpin2018/kl/
```

For example, `results.single.oai.summary.kl` in `study_summary.json` gives
the single model's OAI scores. Replace `single` with `ensemble` or `oai`
with `most` for the other results.

To verify checkpoint hashes, saved logits, predictions, Grad-CAMs and
metrics again, keep the full job directory, including `REVISION`. Use the
same Git commit and Tiulpin 2018 environment. The following command
refreshes `study_summary.json` without retraining.

```bash
(
  set -eu
  export JOB="${KNEEOA_RUNS:?Set the baseline paths first}/t18"
  bash scripts/methods/tiulpin2018/run.sh scores
)
```

For the full study, [check the configured output paths](baselines.md#connect-the-outputs-to-the-study)
and continue to [step 4](reproduction.md#4-run-the-remaining-experiments)
after completing all four baseline families.

### Optional grading check from saved predictions

To score just Tiulpin 2018 without loading checkpoints, activate the
[evaluation environment](environments.md#environments-by-task) and keep `KNEEOA_RUNS` set to
the baseline directory. Both configurations use the model name
`tiulpin2018/kl`, so run the check separately for each results directory.
Choose a new report directory each time.

```bash
(
  set -eu
  export PY="$(command -v python3)"
  scheme="${KNEEOA_RUNS:?Set the baseline paths first}/t18/runs/scheme_c"
  reports="$KNEEOA_RUNS/t18-check-01"
  for variant in single ensemble; do
    bash scripts/evaluation/classification.sh \
      --runs "$scheme/results/$variant" \
      --models tiulpin2018/kl \
      --check --out "$reports/$variant"
  done
)
```

Open `table_ii.csv` in each report directory for the OAI and MOST scores.
See the [report formats](experiments.md#output-files) for units and the
verification results in `results.json`.

## Attribution analysis

The launcher exports predicted-class Grad-CAMs for both configurations.
For Tables IV–V and S4–S5, the [HiResCAM workflow](hirescam.md) instead
reloads the three ensemble checkpoints for each fold.

For each OAI test knee, we summed the three networks' logits on the
unperturbed input to select the predicted KL grade. We explained **that
same grade** in all three networks, including incorrect predictions, and
averaged their positive HiResCAMs within the fold.

At the selected layer, global average pooling followed by a linear
classifier makes each channel's gradient spatially constant. Grad-CAM and
HiResCAM are therefore equivalent for a fixed target at this layer.
We used positive HiResCAM for all three models in the comparison.
See [attribution targets](hirescam.md#models-and-attribution-targets)
for differences from the saved grading predictions. For newly trained
models, use the attribution stages in [step 4](reproduction.md#4-run-the-remaining-experiments).

## Input preparation

Use the [study input layout](inputs.md). Tiulpin 2018 accepts one bilateral
OAI file with 148 landmarks (left then right) or two 74-point files per
participant. If both exist, they must agree. Keep the bilateral files for
Grid41. For MOST, preserve the subject and view directories and the image
filenames used to match radiographs to landmarks.

1. Invert MONOCHROME1 images, then clip bilateral radiographs at the 5th
   and 99th percentiles. Use `ImagerPixelSpacing` with `PixelSpacing` as
   the fallback.
2. Center a nominal 140 mm square on each knee's landmark bounding box.
   Use row and column spacing and zero-pad beyond the image boundary.
   Follow the [DeepKnee image processor](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/Dataset/xray_processor.py)
   for bicubic resizing to 350 × 350 and rescaling to uint16. Mirror left
   knees horizontally once.
3. Convert the knee crop to uint8. For validation and testing, take the central
   300 × 300 crop. For training, adjust brightness and contrast (factors
   0.7–1.3), rotate by up to 15° in either direction and apply
   [gamma correction](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/augmentation.py)
   (0.5 ≤ γ < 3.0). For the 300 × 300 training crop, draw the horizontal
   and vertical offsets independently from 6 to 20 pixels.
4. In the 300 × 300 crop, take rows `[100,228)` and columns `[0,128)` and
   `[172,300)` using zero-based indices. Mirror the second patch horizontally.
   The two 128 × 128 grayscale patches together occupy 128 KiB in FP32.

The launcher saves crop geometry for projecting attribution maps onto the
radiographs. It checks cohort membership, reference grades and cache integrity.
These checks cannot establish anatomical accuracy. We used the same
[landmark quality control](experiments.md#landmark-quality-control) as the
other models and retained all eligible MOST knees in the primary comparison.

## Model and training

Both patches pass through the [same CNN](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/model.py),
sharing convolutional weights and batch normalization layers. Each branch
produces 256 feature maps of size 10 × 10. We applied global average pooling
to each branch, concatenated the resulting features and used a linear
classifier to predict five KL grades.

For a fold with `N` OAI training knees, we used the following procedure.

1. **Normalization.** Following the [reference training loop](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/own_codes/train.py),
   draw `floor(N/5)` knees per grade with replacement using seed 42 and
   shuffle them. Use only the first patch from each center crop, scaled to
   [0, 1]. Average the batch means and the batch sample standard deviations
   separately. Apply these two values to both patches during OAI training
   and validation and on both the OAI and MOST test sets.
2. **Training.** For each network, draw `15 × floor(N/5)` knees per grade
   with replacement using its own seed. Shuffle this fixed pool each epoch
   and take the first 32,000 entries. Train for 100 epochs with cross-entropy,
   batch size 64, dropout 0.2 and Adam (constant learning rate 0.01, weight
   decay 0.0001). Each epoch has 500 updates, for 50,000 in total.
3. **Checkpoint selection.** Evaluate validation QWK after every epoch.
   Select the highest QWK at full precision, keeping the earliest epoch in a tie.
   The original implementation rounded QWK before selection. Use the same
   checkpoint for both test cohorts.

## Tests

In the Tiulpin 2018 environment, run the CPU tests from the repository
root. They use synthetic inputs to check preprocessing, training,
checkpoint selection, single and ensemble predictions and Grad-CAMs.
They require no study data.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_tiulpin2018*.py' -v
```
