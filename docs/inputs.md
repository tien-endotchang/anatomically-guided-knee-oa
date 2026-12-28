# Prepare the study cohorts

## 1. Install the software

For the two primary models, start in a new shell at the repository root on Linux
or macOS. Use Python 3.11. For training, follow the [CUDA notes](environments.md).
Keep the same shell and working directory throughout. If you also plan to run
the [synthetic CPU check](../README.md#cpu-check), do it in its own environment.
For all comparisons, use [study preparation](reproduction.md) instead.

The following example keeps derived files and reconstructed identifiers in
a private folder. Choose a location outside the repository.

```bash
python3.11 -m venv .venv-ours
source .venv-ours/bin/activate
python -m pip install -r requirements/ours.txt
umask 077
private="$HOME/kneeoa-private"
mkdir -p "$private"
export KNEEOA_SPLIT_DIR="$private/splits"
```

Use a fresh split folder for each cohort. Keep the HDF5 file, IDs and results private.

## 2. Prepare the OAI patch file

Obtain [OAI baseline data](https://www.oaiknowledgebase.com/about/FAQs/) (V00)
and the corresponding landmark files separately. The full cohort is required
even if you only want to restore the test membership. A test-only collection
will fail the order and size checks. BoneFinder and its models are external
tools. This workflow starts from existing landmarks.

If you already have a compatible OAI patch file, set `KNEEOA_OAI_H5` to its absolute path and go to step 3.

```bash
export KNEEOA_OAI_H5="/path/to/your/oai.h5"
```

### Starting from X-rays

Organize your inputs like this. Use the same numeric participant ID for each pair of files.

```text
oai/
├── images/
│   └── <participant-id>.dcm
├── points/
│   └── <participant-id>.pts
└── kxr_sq_bu00.txt
```

- **Images** — one bilateral DICOM X-ray per participant, named with the numeric participant ID.
- **Landmarks** — a matching BoneFinder `.pts` file with 74 points for the left knee followed by 74 for the right.
- **Grades** — the original `kxr_sq_bu00.txt` table containing KL and OARSI grades.

Replace `/path/to/oai` with your folder. This command saves 41 patches of 16 × 16 pixels per knee and their grades in one HDF5 file (`.h5`).

```bash
PYTHONPATH=src python -m kneeoa.methods.ours.preprocessing.prepare_oai \
  --images "/path/to/oai/images" \
  --points "/path/to/oai/points" \
  --labels "/path/to/oai/kxr_sq_bu00.txt" \
  --out "$private/oai_v00"
```

After extraction, set the path to the generated file.

```bash
export KNEEOA_OAI_H5="$private/oai_v00/V00_knee_patches_patient_grouped_16_100_all_feature.h5"
```

## 3. Restore the OAI split

Run this once after preparing the OAI file.

```bash
PYTHONPATH=src python -m kneeoa.data.generate_cv_folds --restore
PYTHONPATH=src python -m kneeoa.data.generate_cv_folds
```

The command combines [split_index.csv](../manifests/oai/split_index.csv) with your local OAI file to reconstruct the study split. It saves `splits.json` and `cv_folds.json` under `KNEEOA_SPLIT_DIR`.
The second command replays the assignments to check the order and labels against the HDF5.
Keep that variable set for training and evaluation. If both JSON files already
exist, the command validates and reuses them. Without the variable, the default
is `manifests/oai/qc_v2/`. Private JSON files there will stop the synthetic CPU check.

We recommend checking the inputs before training and whenever the data change.

```bash
PYTHONPATH=src python -m kneeoa.check_oai
```

Expect **7,150 development knees** and **1,794 held-out test knees**. The check also reports valid OARSI grade counts. For a file containing only KL grades, `PYTHONPATH=src python -m kneeoa.check_oai --task kl`
can check that subset of labels. The primary launcher fits both models and
requires the six OARSI fields, with missing values preserved.

You can now [train and test on OAI](p0.md). Only continue below if you also
want to evaluate on MOST.

<details>
<summary>How does split_index.csv assign knees to folds?</summary>

Each row corresponds to one eligible knee. The extractor sorts the participant IDs from the image filenames. The split script follows that order, reading the left knee before the right and skipping knees with missing KL or no patches. A participant can contribute one or two rows.

The index stores assignments without identifiers or grades. Restoring the split requires the same 8,953 eligible knees in the same order. A checksum verifies the assignments, knee IDs and KL grades.

| Example row | Meaning |
| --- | --- |
| `train,3` | Originally in training. In five-fold cross-validation, this knee is used for validation in fold 3 and training in the other four folds. |
| `val,2` | Originally in validation. This knee joins the development set and is used for validation in fold 2. |
| `test,test` | Held out of all training and validation. Every fold evaluates on this same test set. |
| `val,exclude` | A knee excluded by landmark quality control. |

See the [landmark QC policy](experiments.md#landmark-quality-control). Nine knee-level exclusions leave 8,944 of the original 8,953 knees. Both knees of a participant stay together. Each development knee is used for validation exactly once.

</details>

## 4. External evaluation on MOST

[MOST baseline data](https://agingresearchbiobank.nia.nih.gov/studies/most/details) are used only for external evaluation. The initial archives contain KL.
The [additional inference stage](reproduction.md) exports all six OARSI heads.

If you already have compatible MOST patches, set `export KNEEOA_MOST_H5="/absolute/path/to/your/file.h5"` and skip the extraction below.

<details>
<summary>Prepare MOST baseline X-rays (M00)</summary>

Use matching subfolders under the image and landmark directories. For example, a view folder named `PA10` should contain these corresponding files.

```text
images/<MOSTID>/<subject>/PA10/<image>.dcm
points/<MOSTID>/<subject>/PA10/<image>_L.pts
points/<MOSTID>/<subject>/PA10/<image>_R.pts
```

Each landmark file contains 74 points. The baseline grade table must include `MOSTID` and both sides of the KL, JSM, JSL, OSFM, OSTM, OSTL and OSFL fields (e.g. `V0XLKL`). Replace `/path/to/most` with your folder.

```bash
PYTHONPATH=src python -m kneeoa.methods.ours.preprocessing.prepare_most \
  --images "/path/to/most/images" \
  --points "/path/to/most/points" \
  --labels "/path/to/most/MOST_labels.csv" \
  --out "$private/most_m00"
export KNEEOA_MOST_H5="$private/most_m00/MOST_M00_knee_patches_16_100.h5"
```

</details>

After training, follow [external evaluation](p0.md#external-evaluation) using the same run directory.
