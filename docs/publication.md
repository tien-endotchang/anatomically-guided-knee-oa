# Manuscript tables and figures

We generated the tables and figures from saved predictions and attribution
results. The manuscript text, captions, landmark labels and journal template
are maintained separately. Keep all study inputs and outputs outside the repository.

## What you can reproduce

| Starting point | What to do |
| --- | --- |
| Source code only | [Check the software](#check-the-software-without-study-data) on synthetic examples. |
| Saved predictions for individual models | [Recompute grading scores](experiments.md#individual-model-checks) for the available models and cohorts. |
| Newly trained models | Follow the [independent study workflow](reproduction.md) to generate the results, LaTeX tables and confusion matrices. New fits can yield different estimates. |
| Original study archives | The [author workflow](#author-workflow) also recreates the radiograph panels and compares the results with the authors' reference files. |

Figure 7 shows nine selected OAI knees. Recreating the original radiograph
panels requires the authors' private case list. The quantitative analyses
use the eligible test knees for each endpoint.

## Check the software without study data

Run from the repository root in Bash. If you already have a Python 3.11
environment with the [publication dependencies](../requirements/publication.txt),
activate it and skip installation. Otherwise, start in a fresh environment.

```bash
python3.11 -m venv .venv-publication
source .venv-publication/bin/activate
python -m pip install -r requirements/publication.txt
```

```bash
bash scripts/reporting/check_publication.sh
```

Expect `OK`. This tests the command interfaces, calculations and layouts on
synthetic inputs. It requires no study files, GPU or HCGN source download.
For the [model parameter checks](training-revisions.md#parameter-counts-and-input-sizes)
and [full test suite](training-revisions.md#full-test-suite),
complete [HCGN setup](hcgn.md#restore-the-study-files) first.

## Generate tables and confusion matrices

The [independent workflow](reproduction.md#5-find-and-verify-the-results) writes
LaTeX files to `$out/tables/tables/` and confusion matrices to
`$out/matrices/figures/`. To render either output again, you need all eight
[numerical stages](numerics.md) and their manifests in `$out/numbers/`.

Set `out` to the completed study run (`run-01` in the example). If you used
`out` for an individual model, update it first. Choose a new `build` directory
outside `numbers/` and keep the same shell for verification.

```bash
umask 077
out="${out:-$HOME/kneeoa-private/run-01}"
numbers="$out/numbers"
build="$HOME/kneeoa-private/render-01"
bash command_publication.sh tables --numbers "$numbers" --out "$build/tables"
bash command_publication.sh matrices --numbers "$numbers" --out "$build/matrices"
```

| Output under `$build/` | Contents |
| --- | --- |
| `tables/tables/` | 16 LaTeX fragments for Tables I–VI and S1–S7, including separate files for panels C and D of S5 and the reweighting table below Figure S1 |
| `tables/data/values.json` | Unrounded table values, flags for bold entries, and the paired KL differences and intervals in Section III-A |
| `matrices/figures/` | Four PDFs for Figures 5, 6, S1 and S2 |

Both commands read saved results without accessing radiographs or running
inference. Each `--out` directory must be new. The optional `--extra` flag on
`matrices` adds `Figure_4_all.pdf`, an alternative view of all nine single
models on OAI that is excluded from the manuscript.

## Verify generated outputs

Use the same numerical results and point `--out` to each existing build.

```bash
bash command_publication.sh verify --numbers "$numbers" --out "$build/tables"
bash command_publication.sh verify --numbers "$numbers" --out "$build/matrices"
```

Expect `Verified tables 17 files` and `Verified matrices 4 files` with the
default options. Verification checks the files against their manifests and
confirms which numerical results supplied them. Comparing with the authors'
original results requires separate reference files.

## Figure numbering and private materials

The [file inventory](../src/kneeoa/publication/inventory.py) preserves the original
filenames. Use the printed figure numbers when citing the manuscript.

| Figure | Files in `figures/` | Content |
| --- | --- | --- |
| 1 | `Figure_1.pdf` | Joint grading and attribution of the predicted KL grade |
| 2 | `Figure_2a.pdf` through `Figure_2d.pdf` | Anatomically-focused patches and [Grid41](grid41.md#grid-geometry) |
| 3 | `Figure_3a.pdf` and `Figure_3b.pdf` | Six OARSI features |
| 4 | `Figure_7a.pdf` and `Figure_7b.pdf` | Compartment and region masks |
| 5 | `Figure_4.pdf` | OAI KL confusion matrices for eight single models |
| 6 | `Figure_5.pdf` | OAI OARSI confusion matrices for our single joint model |
| 7 | `Figure_6.pdf` | Positive HiResCAM for nine selected OAI knees |
| S1 | `Figure_S1.pdf` | MOST KL confusion matrices for all 14 configurations |
| S2 | `Figure_S2.pdf` | OAI KL confusion matrix for Tiulpin 2020 B |

Figure 1 uses the KL 3 knee in column six of Figure 7. The patch overlays
show one fold. The whole-knee maps in both figures combine five folds.
Gaussian smoothing and final peak normalization apply only to the
[displayed maps](hirescam.md#methods-and-display). The radiograph panels
and editable Figure 1 files contain image data. Keep them private.

## How we calculated the reported results

The order of averaging depends on the analysis. Within each cohort, all
five folds used the same test set.

| Analysis | Calculation |
| --- | --- |
| [Grading](experiments.md#evaluation-metrics), Tables II–III and S6 | Calculate each score per fold, then report the mean and population SD across the five folds. |
| Confusion matrices, Figures 5–6, S1 and S2 | Pool the counts across folds, then normalize each reference-grade row. |
| [Anatomical associations](hirescam.md), Tables IV and S4 | Average the five normalized heatmaps per knee before calculating compartment-level and region-level correlations. Table IV uses native coverage. Table S4 reports paired differences and intervals under native and common coverage. |
| Quantus, Tables V and S5 | For each metric, average scores over knees with valid scores for all three models within each fold. Weight the five fold means equally. Table S5 includes paired differences, KL 2–4 results and valid faithfulness counts by fold. |

- **Model size (Table II).** Grading parameters exclude localization and
  non-parameter buffers. We counted shared weights once per network and
  summed the parameters of ensemble members. Input size is the FP32 tensor
  size per knee in KiB. The [model checks](training-revisions.md#parameter-counts-and-input-sizes)
  instantiate the networks to verify these counts.
- **Constant predictions (Table S3).** We compared all five joint configurations
  with always predicting grade 0 on the same eligible knees for each feature.
  Grade 0 was the most frequent reference grade except for OSTM on OAI,
  where grade 1 was most frequent.
- **[Patch placement](grid41.md#compare-the-two-placements) (Tables VI and S7).** We calculated QWK
  differences as anatomical minus Grid41 before rounding. Panel C of Table VI
  averages QWK across the six OARSI features. Table S7 reports each feature.
- **[Loss weights](training-revisions.md#loss-weight-sensitivity) (Table S2).**
  We trained 15 models for validation, one for each OARSI weight (0.2, 0.5
  and 1.0) in each fold. The primary comparisons used the separately trained
  joint MIL models with weight 0.5.

### Two analyses on MOST

To assess the effect of possible localization errors, we
[rescored the original predictions](numerics.md#most-landmark-overlap) after
excluding knees from participants whose left and right landmark ranges
overlapped horizontally (supplement p. 1). We omitted 30 knees for KL and
28 per OARSI feature. The largest absolute changes in QWK × 100 were
0.06 points for KL and 0.41 for OARSI. This analysis runs separately from
the eight numerical stages.

The [grade reweighting analysis](numerics.md#most-grade-reweighting) below
Figure S1 kept all knees. Within each fold we reweighted the MOST confusion
matrix to match the OAI test KL distribution, recomputed accuracy and QWK,
then averaged the five estimates. Our single joint model's KL QWK changed
from 82.67 to 78.70. The `kl` stage supplies these results to
`Table_Agreement.tex`.

## Author workflow

Use the original study archives for the steps below. With newly trained
models, `command_publication.sh` supports `numbers`, `tables`, `matrices` and
`verify`. It rejects `figures`, `all`, `--reference` and `--proof` for those fits.

<details>
<summary>Recompute the original statistics and render the radiograph panels</summary>

Start at the repository root in the publication environment. Use a fresh
working directory and the [restored OAI split](inputs.md#3-restore-the-oai-split).

```bash
umask 077
private="$HOME/kneeoa-private"
export KNEEOA_SPLIT_DIR="$private/splits"
work="$private/publication-01"
mkdir -p "$work"
config="$work/inputs.local.json"
images="$work/hirescam.local.json"
numbers="$work/numbers"
assets="$work/assets"
cp -n docs/numerics.example.json "$config"
cp -n docs/hirescam.example.json "$images"
```

Edit the two copies. Paths in each JSON file are relative to its directory.
When resuming, reuse the edited files and skip both copy commands.

- **Numerical inputs.** Follow the [input inventory](numerics.md) for saved
  predictions, training records and cohort files. Set `hirescam` to the
  original run containing the saved heatmaps, anatomical measurements and
  perturbation scores.
- **Figure inputs.** Follow the [HiResCAM input guide](hirescam.md#archived-models)
  for the DICOMs, landmarks, model archives and private selection file.
  The renderer checks the nine cases, their order and reference grades.
  The selection file and images are excluded from the repository.

```bash
bash command_publication.sh numbers --config "$config" --numbers "$numbers"
```

Expect `Verified all numerical stages`. The command reuses saved predictions
and perturbation scores. If the eight stages are complete, set `numbers`
to their existing parent directory and skip this command.

| Stage | Manuscript and supplementary results |
| --- | --- |
| `kl` | Table II, paired KL differences in Section III-A, Figures 5, S1 and S2, MOST reweighting |
| `oarsi` | Tables III and S6, Figure 6 |
| `cohort` | Grade distributions, fold sizes and constant predictors (Tables I, S1 and S3) |
| `loss` | Validation by OARSI loss weight (Table S2) |
| `grid` | Patch placement (Tables VI and S7) |
| `coverage` | Anatomical associations (Tables IV and S4) |
| `quantus` | Attribution metrics (Tables V and S5) |
| `geometry` | Patch size and overlap between patches on the same knee (supplement pp. 1–2) |

For figures alone, use a new output directory. The renderer uses DejaVu
fonts by default.

```bash
bash command_publication.sh figures --numbers "$numbers" --config "$config" \
  --images "$images" --out "$work/graphics"
```

This produces the 14 figure PDFs and private `figure1/` materials, including
the editable SVG, 41 patches, maps, overlays and coordinates. For a complete
build with the original fonts, use `all` below instead of running `figures`.

</details>

<details>
<summary>Compare the complete build with the original tables, figures and numerical results</summary>

Keep the variables from the previous section. Set `reference` to the private
directory of 30 original CSVs and `proof` to the independent manuscript
project containing `tables/` and `figures/`. Prepare the
[font configuration](publication.fonts.example.json) with licensed font files
and the specified subfont indices. Use the original rendering libraries and
PDF timestamp for byte comparisons.

```bash
reference="$private/reference"
proof="$private/manuscript"
fonts="$private/fonts.local.json"
export SOURCE_DATE_EPOCH=1798252568
bash command_publication.sh all --numbers "$numbers" --config "$config" \
  --images "$images" --fonts "$fonts" --out "$assets"
bash command_publication.sh verify --numbers "$numbers" --out "$assets" \
  --reference "$reference" --proof "$proof"
```

`all` renders tables and figures from existing numerical results. It leaves
the CSVs and manuscript unchanged. For an itemized comparison, run the
following command.

```bash
PYTHONPATH=src python -B tools/check_paper.py --numbers "$numbers" \
  --reference "$reference" --assets "$assets" --proof "$proof"
```

- `--reference` checks the [reference inventory](../src/kneeoa/numerics/reference.json)
  and compares 30 CSVs (2,737 rows, 21,511 numeric cells) with an absolute
  tolerance of `1e-10` for numeric values. The separate MOST landmark analysis
  has its own check.
- `--proof` compares the 16 included LaTeX fragments and 14 figure PDFs byte
  for byte. It excludes the optional nine-model matrix, captions, manuscript
  text and page layout. Font or library changes can alter PDF bytes.

</details>

<details>
<summary>Edit a layout without recomputing statistics</summary>

Copy the [table templates](../src/kneeoa/publication/layout) outside the
repository and pass the copy's path with `--layout` to `tables` or `all`.
The [renderer](../src/kneeoa/publication/tables.py) fills
`\StudyCell{format}{key}` from the named values, checks for missing or unused
table fields and preserves a trailing space with `\StudySpace{}`. The S3 note
uses the most frequent reference grade for each cohort and feature.

Figure 1 shows patches 12, 15 and 37 in the 41-patch input (counting from 1).
Its wider crop includes all 74 landmarks. The renderer checks that the
shared image area and heatmap match Figure 7. Keep the original manuscript
project intact when testing layout changes.

</details>
