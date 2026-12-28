# Experiment map

The [manuscript guide](../README.md#results-and-manuscript-guide) uses printed
figure and table numbers. Use the [publication workflow](publication.md) for the
paper layouts. Standalone diagnostic reports retain their original filenames.

| Output | Analysis |
| --- | --- |
| Table I | OAI training/validation, OAI test and MOST grade distributions |
| Table II | Model sizes, KL performance and paired comparisons |
| Table III | Feature-specific OARSI agreement on OAI and MOST |
| Table IV | Native coverage, two compartment contrasts and six regional correlations, OAI KL 2–4 |
| Table V | Four Quantus measures for predicted KL, all OAI test grades |
| Table VI | Anatomical placement minus Grid41 on OAI |
| Figures 1–4 | Workflow and anatomical schematics |
| Figures 5–6 | Single-model KL and OARSI confusion matrices on OAI |
| Figure 7 | Five-fit HiResCAM display, nine fixed OAI knees |
| Figures S1–S2 | MOST KL matrices and Tiulpin 2020 B on OAI |

See the [HiResCAM guide](hirescam.md) for the three attribution models.

## Classification

[Tiulpin 2018](tiulpin2018.md) uses the three-seed ensemble within each fold for the main comparison. Report seed 42 separately.

[Tiulpin 2020](tiulpin2020.md) contributes the KL-only SE-ResNet-50 and
the same-fold joint ensemble. Table III uses the ensemble's six feature heads.
The SE-ResNet-50 joint component is available separately for a comparison
that holds the encoder architecture fixed.

Use the same patient-grouped OAI development folds for every model.
Each selected fold checkpoint predicts the full fixed OAI test set and MOST without fine-tuning.
Score each fold separately before computing the arithmetic mean and population standard deviation (ddof 0).
Use accuracy, support-weighted F1 with zero_division=0, and quadratic weighted Cohen's kappa.
CSV means and SDs are percentages. JSON values are fractions.
For Figure 5, sum the five raw confusion matrices and normalize each true-grade row.
All five folds have identical test support, so this equals averaging row-normalized matrices.

Run `scripts/evaluation/classification.sh` without a model filter for the eight-configuration classification check. Use the [publication workflow](publication.md) for the full tables.
A missing model or fold stops the run. For partial comparisons, specify `--models` and optionally
`--datasets oai` or `--datasets most`. Only selected outputs appear. See the [baseline guides](baselines.md) for the method-specific runs roots.
The CSVs contain scores, not architecture metadata or manuscript formatting.

## Cohorts

The fixed OAI split contains 7,150 development knees and 1,794 test knees. MOST has 5,376 valid KL knees.
Use the same OAI split index for every method. The earlier manuscript used different OAI counts.
Table I uses corrected OAI auxiliary labels in model head order and named MOST fields.
KL grades range from 0 to 4. OARSI grades range from 0 to 3. Count out-of-range feature codes,
including MOST 8 and missing -999, as missing for that feature only. Grade 4 is inapplicable to OARSI.
The frozen reference hashes cover the raw labels before counting missing values.

### Table I layout

Append `--paper runs/evaluation/paper` to the distribution command to create a wide CSV,
a PNG preview and a LaTeX table in a new directory. The long CSV remains available at
`--out`. The internal split name `oai_dev` means Train/Val (OAI), with each development
knee counted once. Each feature column includes its own missing count.
The MOST preprocessing rounds nonnegative fractional JSN grades to the nearest integer,
with half grades rounded up. This affects descriptive counts only for KL-only MOST evaluation.

### MOST external evaluation

All methods use the original preprocessed MOST baseline cohort. Of 3,026
participants, 3,015 had landmark metadata and 2,734 had preprocessed images
in the reference H5. Excluding 92 knees without valid KL grades leaves 5,376
of 5,468 knees from 2,731 participants. The external cohort retains the original
landmarks. A geometry screen flagged overlapping horizontal landmark ranges
in 24 participants, including six with valid grades for both knees. These
flags were not adjudicated and could affect localization and external scores.
They do not change the evaluation set.

### Landmark quality control

Version 2 applies knee-level QC to the original OAI development folds.
Review bilateral landmark overlap, reversed horizontal order and incomplete
patch extraction against the source radiographs. Retain a correctly localized
knee with valid KL even if the opposite knee is excluded. In 21 unilateral
arthroplasty cases the ungraded side was already absent. A missing KL grade
alone does not establish arthroplasty.

The index retains all 8,953 source rows in HDF5 order. Nine rows are marked
`exclude` before constructing either split JSON. One boundary case yielded 33
of 41 patches, four knees had landmarks on the opposite knee, and both knees
of two participants failed localization with reversed landmark order.
The exclusions reflect the reviewed images. The flags alone do not trigger
automatic removal. All 1,794 held-out knees and every remaining development
fold assignment retain their original order. The resulting pool has 7,150
knees from 3,602 patients. No group splitter is refitted.

Restore with `python -m kneeoa.data.generate_cv_folds --restore` under
`PYTHONPATH=src`. The default directory is `manifests/oai/qc_v2/`. If overriding
KNEEOA_SPLIT_DIR, use an empty directory for this version. For an independent
HDF5 replay run the same command without --restore. Keep earlier experiments
and their manifests separate. Use new runs and ROI cache directories for QC v2.
The evaluator checks the protocol digest whenever metrics.json is supplied.
Use --check for study results, since predictions alone cannot establish
which training cohort produced them.
