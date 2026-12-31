# Prepare the study cohorts

For the KL-only and joint models, complete **steps 1–3 for OAI**. For external
evaluation, add [MOST](#4-external-evaluation-on-most) and
[verify both cohorts](#5-verify-both-cohorts). No trained weights are needed
for these checks. For all baselines and analyses, follow the
[full workflow](reproduction.md) and use this page for the file layouts.

## 1. Install the software

Start in the repository root in a new Bash shell on Linux or macOS. Use
Python 3.11 and keep the same shell for all steps. Preparation runs on CPU.
Training requires a Git checkout and [CUDA](environments.md#devices-and-training).
To try the code without study data, run the [synthetic CPU check](../README.md#cpu-check)
in a separate environment.

Choose a private folder outside the checkout. The example restricts newly
created files to your account. Keep the images, landmarks, grades, HDF5 files,
split files and logs private. Extraction logs can contain participant IDs.

```bash
python3.11 -m venv .venv-ours
source .venv-ours/bin/activate
python -m pip install -r requirements/ours.txt
umask 077
private="$HOME/kneeoa-private"
mkdir -p "$private"
export KNEEOA_SPLIT_DIR="$private/splits"
```

Use a fresh split directory for a new reconstruction. Keep the same OAI split
for training and all evaluations, including MOST.

## 2. Prepare the OAI patch file

You need the **full baseline cohort (V00)** to restore the split, even for
test-only evaluation. Choose one of the two paths below.

**Existing study HDF5.** Set the absolute path and go to [step 3](#3-restore-the-oai-split).

```bash
export KNEEOA_OAI_H5="/path/to/your/oai.h5"
```

**Starting from radiographs.** Obtain the bilateral fixed-flexion knee
radiographs and baseline grades through [OAI](https://www.oaiknowledgebase.com/resource-library/about-oai/).
Both extractors start from existing BoneFinder landmarks. If you need to
generate them, request the software and a knee model with the same 74-point
ordering from the BoneFinder team. This repository does not run landmark
detection. See [Data and access](../README.md#data-and-access) for cohort
access and licensing information.

### Match each image to its landmarks and grades

Organize a local copy as shown. The names below are the inputs expected by
the script and may differ from the download layout.

```text
oai/
├── images/<id>.dcm
├── points/<id>.pts
└── kxr_sq_bu00.txt
```

- Use one bilateral DICOM per participant. The reader scans only the top
  level of `images/` for numeric filenames ending in `.dcm`. Match the stem
  exactly to the participant ID in the grade table and the `.pts` filename.
- Use **one combined file per participant** with 148 points in BoneFinder
  order. The first 74 describe the participant's left knee and the next 74
  the right. Two separate side files alone will be skipped.
- Use the original pipe-delimited `kxr_sq_bu00.txt` (version 0.8) with ID
  in the first column, `SIDE` (1 right, 2 left), `READPRJ` and the OAI
  fields below. The [reader](../src/kneeoa/methods/ours/preprocessing/prepare_oai.py)
  checks projects 15, 37 and 42 in that order and stops once it has rows for
  both sides. A blank grade in a selected row stays missing (`-999`).
  Grade 0 is valid.

<details>
<summary>Example landmark file format</summary>

Use pixel coordinates in the original, unflipped DICOM. Put one numeric
`x y` pair per line between braces on separate lines. This abbreviated
example shows the layout. Replace the ellipsis with the remaining pairs.
For MOST, each side file contains 74 pairs.

```text
version: 1
n_points: 148
{
1200.5 840.0
1203.0 846.5
...
}
```

</details>

### OAI DICOM headers for the full study

Keep the original bilateral radiographs. The [full study check](reproduction.md#check-grid41-before-training)
reads the following fields before training, including when you supply prepared HDF5 files.

| Radiographs | Required fields |
| --- | --- |
| All 4,504 eligible participants | Positive `Rows` and `Columns`, one frame (`NumberOfFrames` may be absent), `SamplesPerPixel` of 1 and `PhotometricInterpretation` of `MONOCHROME1` or `MONOCHROME2`. The baseline crops also require row and column spacing in mm. |
| 902 test participants | `PatientID` must match the participant ID in the split and filename. Each bilateral radiograph must have a nonempty `SOPInstanceUID` unique within the test set. The anatomical analysis requires equal row and column spacing. |

The baseline readers use `ImagerPixelSpacing` if it contains two positive,
finite numbers. Otherwise they try `PixelSpacing`. The [header check](../src/kneeoa/data/oai_headers.py)
uses the same order. If the first valid pair has unequal values on a test
image, the check stops. Do not substitute a default spacing or edit identifiers
to make a file pass. Check that the file came from the correct baseline visit
and that the original headers were preserved.

### Grade columns for OAI and MOST

| Grade | OAI (side given by `SIDE`) | MOST left | MOST right |
| --- | --- | --- | --- |
| KL | `V00XRKL` | `V0XLKL` | `V0XRKL` |
| JSNM | `V00XRJSM` | `V0XLJSM` | `V0XRJSM` |
| JSNL | `V00XRJSL` | `V0XLJSL` | `V0XRJSL` |
| OSFM | `V00XROSFM` | `V0XLOSFM` | `V0XROSFM` |
| OSTM | `V00XROSTM` | `V0XLOSTM` | `V0XROSTM` |
| OSTL | `V00XROSTL` | `V0XLOSTL` | `V0XROSTL` |
| OSFL | `V00XROSFL` | `V0XLOSFL` | `V0XROSFL` |

### Extract the patches

Replace `/path/to/oai` with your local directory. Use a fresh output folder.
Both extractors refuse to overwrite an existing `.npz` or `.h5` output.

```bash
oai="/path/to/oai"
PYTHONPATH=src python -m kneeoa.methods.ours.preprocessing.prepare_oai \
  --images "$oai/images" \
  --points "$oai/points" \
  --labels "$oai/kxr_sq_bu00.txt" \
  --out "$private/oai_v00"
export KNEEOA_OAI_H5="$private/oai_v00/V00_knee_patches_patient_grouped_16_100_all_feature.h5"
```

The extractor writes `id_shapes_LR_V00.npz` and the HDF5 file above. A
bilateral image can contribute just one knee if the other lacks a KL grade.

<details>
<summary>How to recognize a compatible patch file</summary>

Both extractors use the [same patch code](../src/kneeoa/methods/ours/preprocessing/patch_extraction.py)
with landmarks 9–26 and 44–66 (zero-based, inclusive) on each knee. They clip
each radiograph at its 5th and 99th percentiles and scale it to 0–65,535.
For an image of height `H` and width `W`, the nominal patch width is
`100 × sqrt(H × W / (3560 × 4320))` pixels. They resize each patch to
16 × 16 and flip left-knee patches horizontally. The [loader](../src/kneeoa/methods/ours/dataset.py)
divides by 65,535 before standardization. Do not pre-normalize the stored patches.

The OAI file contains `patient_ids_order` and `global_patch_point_indices_definition`.
Each `<id>_L` or `<id>_R` group records `patch_source_point_indices`,
`kl_grade` (shape `(1,)`) and `aux_feature` (shape `(1, 6)`, ordered JSNM,
JSNL, OSFM, OSTM, OSTL, OSFL). Each retained knee has `float32` patches
of shape `(41, 16, 16, 1)`. Keep incomplete knees in the source file for
the next step.

</details>

## 3. Restore the OAI split

**Keep all 8,953 knees with a valid KL grade and at least one extracted
patch until this step.** The [split index](../manifests/oai/split_index.csv)
marks the nine [landmark exclusions](experiments.md#landmark-quality-control),
including one knee with only 33 patches. Removing them before restoration
breaks the correspondence between index rows and your file.

```bash
PYTHONPATH=src python -m kneeoa.data.generate_cv_folds --restore
PYTHONPATH=src python -m kneeoa.data.generate_cv_folds
PYTHONPATH=src python -m kneeoa.check_oai
```

1. `--restore` reconstructs `splits.json` and `cv_folds.json` in
   `KNEEOA_SPLIT_DIR`. If both already exist, it validates and reuses them.
2. The second command [replays the assignments](../src/kneeoa/data/generate_cv_folds.py)
   from the local HDF5 and checks all five partitions, knee order and
   retained KL grades. The [split checks](../src/kneeoa/data/cv_protocol.py)
   verify that no participant crosses partitions within a fold and each
   development knee enters validation once.
3. The [input check](../src/kneeoa/check_oai.py) inspects patch shapes and
   grade fields. Look for `Ours kl_oarsi input check passed` and compare
   the reported counts with the table below.

| OAI set | Participants | Knees | Valid per JSN feature | Valid per osteophyte feature |
| --- | ---: | ---: | ---: | ---: |
| Development (`pool_ids`) | 3,602 | 7,150 | 7,150 | 4,399 |
| Test (`test_ids`) | 902 | 1,794 | 1,794 | 1,134 |

The nine exclusions leave **8,944 knees**. The same 1,794 knees form the
test set in all five folds. The 660 test knees
without osteophyte grades in the selected readings were KL 0 (509) or KL 1
(151). Keep missing grades distinct from grade 0.

<details>
<summary>How the index works and what to check if restoration fails</summary>

The index contains no IDs or grades. The extractor sorts the numeric filename
stems as strings. The split code follows `patient_ids_order`, left before
right, skipping absent knee groups, KL `-999` and empty patch arrays.
Each remaining knee consumes one index row, including knees marked `exclude`.
The original training and validation sets form one development pool.
The second column assigns a validation fold (1–5) or marks a test or excluded knee.

| `original_split,validation_fold` | Use in the study |
| --- | --- |
| `train,3` | Development knee used for validation in fold 3 and training in the other four. |
| `val,2` | Development knee used for validation in fold 2. |
| `test,test` | Held out in all five folds. |
| `val,exclude` | Removed during landmark quality control. |

If the row count differs, check for incomplete downloads, skipped landmarks
or premature exclusions. If the count matches but verification fails, check
ID order, side conventions, grade selection and the split directory.
Do not reorder the public index to force a match.

</details>

For OAI alone, keep `KNEEOA_OAI_H5` and `KNEEOA_SPLIT_DIR` set and continue with
[training and evaluation](../README.md#check-the-data-splits).

## 4. External evaluation on MOST

Use [MOST baseline data](https://agingresearchbiobank.nia.nih.gov/studies/most/details)
(M00) only for external evaluation. Keep your OAI files and split in place.

**Existing study HDF5.** Set the absolute path and go to [step 5](#5-verify-both-cohorts).

```bash
export KNEEOA_MOST_H5="/path/to/your/most.h5"
```

**Starting from radiographs.** Mirror the image directory structure under
`points/`. MOST uses **two files of 74 points** for each bilateral image.

```text
most/
├── images/<MOSTID>/<subject>/PA10/<image>.dcm
├── points/<MOSTID>/<subject>/PA10/<image>_L.pts
├── points/<MOSTID>/<subject>/PA10/<image>_R.pts
└── MOST_labels.csv
```

- The [MOST reader](../src/kneeoa/methods/ours/preprocessing/prepare_most.py)
  matches the first five characters of the outer folder name to `MOSTID`.
  Keep the separate imaging subject folder and match the image stem on
  both sides. Use one baseline image per participant in the selected view.
- The reader chooses the first available landmark folder in the order
  `PA10`, `PA05`, `PA15`, then falls back to the first other `PA*` folder
  listed. It chooses before checking the image and both landmark files.
  A missing pair does not trigger a retry with another view.
- `MOST_labels.csv` is an example local filename. Use a comma-separated
  table with one row per `MOSTID` and both sets of `V0X` columns from
  the [grade table](#grade-columns-for-oai-and-most). Keep the original
  missing and invalid codes. A blank or negative KL value on either side
  skips the pair. KL codes 8 and 9 exclude only the affected knee from
  scoring. Fractional JSN grades are rounded to the nearest integer with
  halves rounded up.

Replace `/path/to/most` with your local directory.

```bash
most="/path/to/most"
PYTHONPATH=src python -m kneeoa.methods.ours.preprocessing.prepare_most \
  --images "$most/images" \
  --points "$most/points" \
  --labels "$most/MOST_labels.csv" \
  --out "$private/most_m00"
export KNEEOA_MOST_H5="$private/most_m00/MOST_M00_knee_patches_16_100.h5"
```

The extractor writes `MOST_M00_shapes_LR.npz` and the HDF5 file above.
The file uses `<MOSTID>_L` and `<MOSTID>_R` groups with patches, KL,
`aux_feature` and six individually named OARSI fields used in step 5.

The log counts landmark and grade records **before** reading the DICOMs.
The study had 3,015 such records among 3,026 participants. The HDF5
contained 5,468 knee groups from 2,734 participants. Excluding 92 knees
without valid KL left 5,376 knees from 2,731 participants. If counts differ,
check the image paths and DICOM read errors as well as the landmark pairs.

Keep the original images and points for [baseline comparisons](baselines.md#local-paths)
and the [overlap analysis](numerics.md#most-landmark-overlap).
The four baseline launchers accept the same two directories through
`MOST_IMAGES` and `MOST_POINTS`. The older `MOST_ROOT` layout also works
when both are unset. See the [baseline path settings](baselines.md#set-the-image-and-landmark-paths).

## 5. Verify both cohorts

With both HDF5 paths and `KNEEOA_SPLIT_DIR` still set, run this check before
external evaluation. Choose a new CSV filename on each run.

```bash
bash scripts/evaluation/distribution.sh \
  --oai "$KNEEOA_OAI_H5" \
  --most "$KNEEOA_MOST_H5" \
  --out "$private/cohort_distribution.csv"
```

The [cohort check](../src/kneeoa/evaluation/cohorts.py) compares knee IDs
and stored reference grades against the [study checksums](../manifests/cohorts.json)
for each grade field before counting missing values. A successful run
prints the CSV path. Expect **21 data rows** for seven grades in each of
`oai_dev`, `oai` (held-out test) and `most`. The `knees` column counts
KL-eligible knees. Subtract `missing` to get the count for each feature.
Valid grades are 0–4 for KL and 0–3 for OARSI. An invalid OARSI grade
excludes that knee only for the affected feature.

Compare the OAI counts with step 3. On MOST, expect **5,376** KL grades,
**5,005** OSFL grades, **5,006** OSFM grades and **5,007** grades for each
remaining OARSI feature. If a checksum fails, use the reported cohort and
field to check IDs, side assignments and original grade codes. The checks
do not verify image pixels or landmark coordinates.

After OAI training, use the same run directory for
[MOST KL evaluation](../README.md#most-kl-grading). For the six OARSI
outputs, follow the [joint evaluation instructions](../README.md#most-oarsi-grading).
