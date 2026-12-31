# Reproduce the full study

Follow steps 1–5 to train the models, compare grading performance, run the
ablations, evaluate KL attribution and generate tables and confusion matrices.
New training runs can yield different results even with the same seeds.

**Train the four baseline families separately in step 3.** The
[`all` command](#run-with-existing-baseline-results) requires their results
in advance. For our two seed-42 models alone, use the [primary model guide](p0.md).
For the authors' original predictions and attribution results, see the
[publication guide](publication.md#author-workflow).

## What you need

- Use Bash at the root of a Git checkout. Set up the [Python 3.11 environment](environments.md#environments-by-task)
  for our models, attribution, statistics and figures. [Restore the HCGN files](hcgn.md#restore-the-study-files)
  and run `bash scripts/check_cpu.sh` in that environment. Training requires
  [one visible CUDA GPU](environments.md#devices-and-training).
- Arrange the OAI and MOST baseline radiographs, reference grades and
  BoneFinder landmarks as shown in the [input guide](inputs.md).
  Step 2 prepares the patches, restores the split and checks both patch placements.
- Existing study HDF5 files let you skip anatomical patch extraction. Training the
  baselines still requires radiographs and landmarks from both cohorts.
  **[Grid41](grid41.md#before-training) needs OAI development and test images and landmarks.**
  The attribution analysis uses OAI test images and landmarks.
- Check access to ImageNet weights for [HCGN](hcgn.md#pretrained-weights),
  [DenseNet121](densenet_drs.md#pretrained-weights) and [Tiulpin 2020](tiulpin2020.md#prepare-the-imagenet-weights)
  before training.

## 1. Configure the study

Keep data, settings and outputs outside the checkout. The example uses
the following layout. The launchers create the output directories.

```text
kneeoa-private/
├── experiment.json
├── licensed/
│   ├── oai/
│   └── most/
├── baselines/
│   ├── hcgn/
│   ├── densenet_drs/
│   ├── t18/
│   └── t20/
└── run-01/
```

Choose a new run directory separate from the inputs and baseline outputs.
The commands below copy the [example configuration](reproduction.example.json)
only if you do not already have an `experiment.json` file.

```bash
umask 077
private="$HOME/kneeoa-private"
mkdir -p "$private"
job="$private/experiment.json"
out="$private/run-01"
quantus_device=cpu
mil_device=auto
if [[ ! -e "$job" ]]; then
  cp -n docs/reproduction.example.json "$job"
fi
```

Check `$job` **before running `prepare`**. Paths are absolute or relative to
the directory containing `experiment.json`. The example matches the
[baseline launchers](baselines.md#connect-the-outputs-to-the-study) in step 3.
If you already have a private copy, check all seven baseline paths below.

| Keys | What to supply |
| --- | --- |
| `images`, `points`, `most_labels` | OAI DICOMs, bilateral OAI files with 148 landmarks each, and the MOST label CSV. Keep these paths even with prepared patches. |
| `raw` | OAI labels, MOST images and MOST landmarks. To use prepared patches, replace the entire `raw` object with two top-level entries, `"oai": "licensed/oai.h5"` and `"most": "licensed/most.h5"`. |
| `scheme` | `baselines/t18/runs/scheme_c` |
| `tiulpin` | `baselines/t20/runs/tiulpin2020` |
| `most_cache` | `baselines/t20/inputs/most` |
| `hcgn`, `antony`, `dense`, `drs` | Use the [four paths in the baseline guide](baselines.md#connect-the-outputs-to-the-study). |

Set `quantus_device` to `cpu` (default), `cuda` or `mps` for Quantus
perturbations. Clean HiResCAM uses CPU. The [MOST checks](most-oarsi.md#inference-checks)
follow each joint model's initial device automatically. Keep one CUDA GPU
visible for training and Tiulpin 2020 verification. The older `--device`
spelling is an alias for `--quantus-device`.

Set `mil_device` to `auto` (default), `cpu` or `cuda` for [MIL grading](p0.md#grading-device-and-verification).
With `auto`, the model uses CUDA when available and CPU otherwise.
The first grading stage records the resolved device and software in
`$out/mil-device.json`. Keep this setup for `p0`, `ensemble` and `grid`.
To require GPU inference on a server, set `mil_device=cuda`. Even with
`mil_device=cpu`, training requires one visible CUDA GPU. The launcher
checks this before starting `all`, `p0`, `ensemble`, `grid` or `loss`.

The first run of `command_reproduce.sh` records the paths, MOST format and Quantus device
in `$out/job.json`. Keep these settings and the checkout fixed. Changing
the recorded configuration requires a fresh run directory.

## 2. Prepare the cohorts and restore the OAI split

Run this block in the same Bash shell as step 1. It builds or reuses the
patch files, restores the five participant-level folds from the public
index and exports the paths for step 3.

```bash
bash command_reproduce.sh prepare --config "$job" --out "$out" --quantus-device "$quantus_device" &&
KNEEOA_OAI_H5="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["oai"])' "$out/inputs.json")" &&
KNEEOA_MOST_H5="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["most"])' "$out/inputs.json")" &&
export KNEEOA_OAI_H5 KNEEOA_MOST_H5 KNEEOA_SPLIT_DIR="$out/splits"
```

Expect `Verified frozen OAI split`. Each of the 7,150 development knees
enters validation once. All folds share 1,794 OAI test knees from 902 participants.
Before training, [verify both cohorts](inputs.md#5-verify-both-cohorts)
with the exported paths. Use a new CSV filename each time.

```bash
PY="$(command -v python3)" bash scripts/evaluation/distribution.sh \
  --oai "$KNEEOA_OAI_H5" --most "$KNEEOA_MOST_H5" \
  --out "$out/cohort_distribution.csv"
```

Expect 21 data rows, including 5,376 KL-graded MOST knees. If either
command fails, resolve the error before continuing.

### Check Grid41 before training

For the full study, run this CPU check before starting the 55 baseline training
runs. If you only plan to train a baseline, skip this check. It uses the OAI
HDF5 file, split, DICOMs and landmarks and needs no baseline outputs or
pretrained weights.

```bash
bash command_reproduce.sh grid-check --config "$job" --out "$out" --quantus-device "$quantus_device"
```

Each run checks the [OAI DICOM headers](inputs.md#oai-dicom-headers-for-the-full-study)
before opening the grid cache. Look for confirmation that 4,504 radiographs
meet the baseline requirements and that the 902 test radiographs have matching
participant IDs, unique image UIDs and equal row and column spacing. The log
reports how many test images used each spacing field and grayscale mode.
Using `PixelSpacing` as a fallback is expected.

On the first run, the check also decodes the images, reproduces the anatomical
patches and compares them with the HDF5 file. It extracts [Grid41 patches](grid41.md#verify-patch-extraction)
for the same 8,944 knees and verifies the folds. If a check fails, resolve
the reported errors before training. Use a [fresh run directory](#resume-an-interrupted-run)
if you replace images or landmarks after building the cache.

Expect `Verified 41-patch grid and anatomical replay on the same folds`.
Keep `$out/grid/cache/` for step 4. No model is trained in this step.

## 3. Train and evaluate the baselines

Set the [baseline paths](baselines.md#local-paths). Point `MOST_IMAGES`
and `MOST_POINTS` to the same directories as `raw.most_images` and
`raw.most_points` in the example. With prepared HDF5 files, use the raw
data from which they were made. For the layout above, use `oai="$private/licensed/oai"` and
`most="$private/licensed/most"`. Keep the three paths exported in step 2
when switching environments or shells. Reset `PY` after each activation.

| Baseline guide | Training runs | KL configurations | Prediction files used in Table II |
| --- | ---: | ---: | ---: |
| [HCGN](hcgn.md#running) | 5 | 1 | 10 |
| [AntonyCNN and DenseNet121](densenet_drs.md#running) | 20 | 3 | 30 |
| [Tiulpin 2018](tiulpin2018.md#train-and-evaluate) | 15 | 2 | 20 |
| [Tiulpin 2020](tiulpin2020.md#before-training) | 15 | 4 | 40 |
| **Total** | **55** | **10** | **100** |

Run each study in its [own environment](environments.md#baseline-environments). Each reported
configuration contributes one prediction file per fold and cohort.
The [DenseNet workflow](densenet_drs.md#outputs) also saves 20 files for
the individual seed-21 and seed-84 models. Keep the checkpoints,
training records, prediction files and Tiulpin 2020 MOST ROI cache for
checkpoint checks and attribution. Use the current Tiulpin 2020 launcher.
Its ten MOST joint-logit files are required in addition to the 40 standard files.

## 4. Run the remaining experiments

Reactivate the Python 3.11 [publication environment](environments.md#reactivate-an-environment)
with the original `job`, `out`, `mil_device` and `quantus_device` values. Keep the OAI
images and landmarks accessible for the development and test participants.

```bash
(
  set -e
  for step in check most-t20 p0 ensemble most-ours grid loss \
              prepare-cam hirescam anatomy quantus numbers tables matrices
  do
    bash command_reproduce.sh "$step" --config "$job" --out "$out" \
      --quantus-device "$quantus_device" --mil-inference-device "$mil_device"
  done
)
```

The loop checks Tiulpin 2020 before training our models and checks our
MOST outputs before the ablations. For an optional [full replay](most-oarsi.md#inference-checks),
add `--verify-full` to `p0`, `most-t20` and `most-ours` only, or use it with `all`.
The `p0` check covers both OAI models and KL-only MOST. The other two
commands verify joint MOST inference for all five members.

The loop stops at the first failure. Check the last `Running` message
and the error before [resuming](#resume-an-interrupted-run).

| Stage | What it does |
| --- | --- |
| `check` | Recheck the OAI DICOM headers and landmarks. Verify cohorts, labels, folds, 100 baseline prediction files and model pairing. |
| `most-t20` | Verify the ten member files and check the Tiulpin 2020 checkpoints on CUDA. Prepare [MOST OARSI scoring](most-oarsi.md) for A, B and A+B. |
| `p0` | Train and evaluate our [KL-only and joint models](p0.md) with seed 42. |
| `ensemble` | Add seeds 21 and 84 and [combine predictions within each fold](p0.md#three-seed-ensemble). |
| `most-ours` | Check the three MIL members on the recorded device and prepare MOST scoring for seed 42 and the ensemble (Tables III, S3 and S6). |
| `grid` | Verify and reuse the cache from [step 2](#check-grid41-before-training) to train and evaluate both Grid41 models. The `numbers` stage compares them with the `p0` models. |
| `loss` | Compare three [OARSI loss weights](training-revisions.md#loss-weight-sensitivity) on validation folds (Table S2). |
| `prepare-cam` | Split bilateral landmarks into per-knee files, reconstruct the OAI test inputs and verify MIL patches against the HDF5 file. |
| `hirescam` | Compute [positive HiResCAM](hirescam.md#models-and-attribution-targets) on CPU for each model's predicted KL grade in each fold. |
| `anatomy` | Project the maps onto each radiograph and save compartment and region measurements under [native coverage](hirescam.md#compartment-level-and-region-level-associations). |
| `quantus` | Compute [four attribution scores](hirescam.md#quantus-metrics) per knee and fold at model input resolution. |
| `numbers` | Run the [eight statistical analyses](numerics.md#numerical-stages-and-output-files), including associations under common coverage. Compute [paired confidence intervals](hirescam.md#calculate-the-manuscript-estimates) for Tables S4 and S5 using 10,000 participant bootstrap resamples. |
| `tables`, `matrices` | Render LaTeX tables and confusion matrices from the numerical results. |

## 5. Find and verify the results

| Result | Path under `$out/` |
| --- | --- |
| KL grading (Table II) | `numbers/kl/kl_classification.csv` |
| OARSI grading (Tables III and S6) | `numbers/oarsi/oarsi_classification.csv` |
| [Grid41 comparisons](grid41.md#compare-the-two-placements) for KL and individual OARSI features (Table VI, panels A–B, and Table S7) | `numbers/grid/grid_comparison.csv` |
| Mean OARSI QWK difference and 95% CI (Table VI, panel C) | `numbers/grid/grid_contrasts.csv`, row `OARSI macro` |
| [Anatomical associations](hirescam.md#reading-the-numerical-exports) (Tables IV and S4) | `numbers/coverage/coverage_rho.csv` and `numbers/coverage/coverage_paired.csv` |
| [Quantus metrics](hirescam.md#reading-the-numerical-exports) (Tables V and S5) | `numbers/quantus/quantus_summary.csv`, `numbers/quantus/quantus_contrasts.csv` and `numbers/quantus/quantus_folds.csv` |
| Tables I–VI and S1–S7 | `tables/tables/` |
| Figures 5, 6, S1 and S2 | `matrices/figures/` |

```bash
(
  set -e
  PYTHONPATH=src python3 -m kneeoa.numerics verify --complete --out "$out/numbers"
  bash command_publication.sh verify --numbers "$out/numbers" --out "$out/tables"
  bash command_publication.sh verify --numbers "$out/numbers" --out "$out/matrices"
)
```

Expect eight `Verified` lines for the statistical analyses, followed by
`Verified tables 17 files` (16 LaTeX fragments and `tables/data/values.json`)
and `Verified matrices 4 files` (four PDFs). These checks confirm that your
outputs are complete and consistent with the numerical results from your run.

For the separate [MOST landmark overlap analysis](numerics.md#most-landmark-overlap)
on supplement p. 1, use `$out/inputs.json`, `$out/numbers/` and the original
MOST landmark files. The [radiograph panels](publication.md#figure-numbering-and-private-materials)
require private study materials, including the nine selected cases for Figure 7.

## Resume an interrupted run

Check the last `Running` message and confirm the previous process has
stopped. Restore the environment, checkout and variables from the same
run. Keep the original input files, paths, split and device settings.
Retry only the interrupted stage. For example, if the scheduler stopped
`ensemble` after two folds of one seed, run

```bash
bash command_reproduce.sh ensemble --config "$job" --out "$out" \
  --quantus-device "$quantus_device" --mil-inference-device "$mil_device"
```

After it finishes, continue the step 4 loop from `most-ours`. Restarting
`all` would repeat steps that require empty destinations.

| Interrupted stage | What the same command can reuse |
| --- | --- |
| [P0 and ensemble](p0.md#resume-training), [Grid41](grid41.md#train-both-models) | Verified folds for each task and seed. Training resumes at the first unfinished fold. |
| [Loss weights](training-revisions.md#loss-weight-sensitivity) | Verified weights and completed folds within an unfinished weight. |
| [HCGN](hcgn.md#running), [AntonyCNN and DenseNet121](densenet_drs.md#running) | Completed training folds and complete five-fold evaluations for each cohort. |
| [Tiulpin 2018](tiulpin2018.md#train-and-evaluate) | Completed seeds within each fold. Once results exist, its own launcher verifies them. |
| [Tiulpin 2020](tiulpin2020.md#before-training) | Completed networks within each fold. If the final summary exists, use the verification command. |
| [Attribution](hirescam.md#measure-attribution-and-run-quantus) | Verified inputs, clean maps by fold and Quantus blocks. Rerun `anatomy` as a whole. |

An unfinished training fold or network restarts at epoch 1. Leave
`.partial-*` directories in place for diagnosis. If a completed output
fails verification, check its inputs and preserve the failed run. Never
rename a partial directory into a completed one or edit its checksums.

- If `prepare` stopped during patch extraction, use a fresh run directory.
  The extractors refuse to overwrite existing `.npz` or `.h5` files.
- After a successful `grid-check`, the cache records the HDF5 checksum,
  folds, code revision and source paths. The cache checks do not hash the
  DICOMs or landmarks. If you replace those files, use a fresh run directory
  even when the paths stay the same.
- Both MOST stages publish their scoring directories only after verification.
  After a failed check, resolve the cause and retry the failed stage. Keep
  successful directories intact. To change verification options, choose an
  unused destination for the stage.
- `numbers`, `tables` and `matrices` each require a
  fresh destination. Set aside only the incomplete directory for that
  stage before rerunning it. To repeat one numerical analysis, see the
  [numerical guide](numerics.md#verify-existing-results).
- Keep the generated files together. `job.json` records the paths, MOST format and Quantus device,
  `inputs.json` and `images.json` supply paths for analysis and attribution,
  and `inputs.checked.json` records checksums from the input checks.
  Never mix outputs from different runs.

## Run with existing baseline results

If all four baseline studies are complete, configure their paths in step 1
and use a fresh output directory. This command runs `prepare`, `grid-check`
and every stage in step 4. It reads the existing baseline results.

```bash
bash command_reproduce.sh all --config "$job" --out "$out" \
  --quantus-device "$quantus_device" --mil-inference-device "$mil_device"
```

Continue with [step 5](#5-find-and-verify-the-results).
