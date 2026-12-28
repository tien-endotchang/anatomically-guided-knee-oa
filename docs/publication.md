# Build the revised manuscript tables and figures

The study code produces assets from retained private study runs. The paper body,
journal template, bibliography and proof sources are maintained by the authors.
Keep all outputs outside the repository. The diagrams and Figure 1 materials
include radiograph pixels, even when they contain no participant identifiers.

## Environment and inputs

Run from the repository root. Use the [P0 training and inference guide](p0.md)
for primary predictions, the [HiResCAM guide](hirescam.md) for the prepared
knee cache, five clean fits, anatomy and Quantus blocks, and the
[numerical input guide](numerics.md) for the remaining prediction archives.
Complete [HCGN setup](hcgn.md#restore-the-study-files) first. The commands below do not train models or redo perturbation inference.

```bash
python3.11 -m venv .venv-publication
source .venv-publication/bin/activate
python -m pip install -r requirements/publication.txt
# Complete HCGN setup before running the full study checks.
python tools/setup_hcgn.py --check
export KNEEOA_SPLIT_DIR=/path/to/private/qc-v2
private=/path/to/private/build
config="$private/inputs.local.json"
images="$private/hirescam.local.json"
numbers="$private/stats"
assets="$private/author"
```

Copy [the numerical example](numerics.example.json) and
[the image example](hirescam.example.json) to those private JSON paths and edit
the inputs. Paths are relative to each configuration. Point the numerical
configuration's hirescam field to the retained private run. Reproducing the
radiograph panels requires the approved nine-case selection in the original
order, the DICOM images and their landmark files. The selection is checked by
digest and grade stratum. This repository contains no selection list, patient
images, checkpoints, private reference CSVs or commercial fonts.

## Compute once and render separately

```bash
bash command_publication.sh numbers --config "$config" --numbers "$numbers"
# For byte-level comparison use the timestamp embedded in the Phase 16G PDFs.
export SOURCE_DATE_EPOCH=1798252568
bash command_publication.sh all --numbers "$numbers" --config "$config" \
  --images "$images" --out "$assets"
bash command_publication.sh verify --numbers "$numbers" --out "$assets"
```

Use a new destination for each build. The numbers command runs the eight
[numerical stages](numerics.md) in dependency order. To repeat one stage,
use its individual command. If a complete set already exists, start with all.
The all command only renders the assets. It never changes the CSV bundles or
edits the manuscript. Its manifest records input manifests, font digests, code,
layout and output digests. Verification checks file integrity and numerical
provenance. An incomplete directory is not a successful build.

For the authors' regression check, append `--reference "$reference"` to any
command. It compares every numerical export against the private CSVs pinned in
[the reference inventory](../src/kneeoa/numerics/reference.json). Without this
option, integrity checks alone cannot establish agreement with the study.
Use `--proof "$proof"` with verify on a full build to compare all 16 table
fragments and 14 included figure PDFs with the uncompressed author source.
The optional nine-model matrix is excluded. The agreement note uses Table_Agreement.tex.

### Only tables or only figures

```bash
bash command_publication.sh tables --numbers "$numbers" --out "$private/text"
bash command_publication.sh matrices --numbers "$numbers" --out "$private/counts"
bash command_publication.sh figures --numbers "$numbers" --images "$images" \
  --config "$config" --out "$private/graphics" --extra
```

All three commands take complete numerical bundles. Tables and confusion
matrices need no image access. Figure commands default to Matplotlib's DejaVu
fonts. For the authors' exact typography and byte comparisons, set
`--fonts "$private/fonts.local.json"` on the rendering command, using
[the font example](publication.fonts.example.json) with licensed files and
the specified subfont indices. Different fonts or rendering libraries can
change PDF bytes and text spacing. The extra flag adds Figure_4_all.pdf for
internal review.

| Output | Content |
| --- | --- |
| data/values.json | Full-precision named results and winner flags selected from the CSVs |
| tables | Main I–VI, supplementary S1–S7, two additional S5 panels and the Fig. S1 agreement table |
| figures | Fourteen active PDFs including panels 2a–d, 3a–b and 4a–b, plus S1 and S2 |
| figure1 | Author-only redraw materials including SVG boards, all 41 native inputs, heatmaps, overlays, coordinates and floating point arrays |

### Edit the layout

Copy [the layouts](../src/kneeoa/publication/layout) to a private directory
and set `--layout "$directory"` for tables or all. Each `\StudyCell{format}{key}`
expands from a named value. Reposition a column or change its width in the
template. The formatting rules live in [tables.py](../src/kneeoa/publication/tables.py).
The renderer rejects unknown cells and unused data. Copy the rendered tables
and included figure PDFs to a **new copy** of the author project. Keep captions,
cross-references, fonts, revision colors and page placement in that project.
For a separate review of the historical wide Table III, replace Table_III.tex
in a private layout copy with [the optional template](../src/kneeoa/publication/alternatives/Table_III_wide.tex).
For the Phase 16G proof, point `--proof` at the author project root containing
`tables/` and `figures/`. Use the clean `revision_v3.tex`, marked
`revision_v3_marked.tex` and `supplement_v3.tex` entry points with
`references_v3.bib`. The separate `response_v8.tex` uses the same project.
Only the included table fragments and figure PDFs participate in the asset check.
Captions and numbered landmark annotations are separate author TeX files.
When a collaborator has edited an exported fragment, compare changes before copying.
Reformatting the paper needs no numerical rerun.

## Figure numbering and private materials

The manifest records the [asset mapping](../src/kneeoa/publication/inventory.py).
The numbers in historical filenames are stable. The article sets the figure order.

| Paper | Asset suffixes after Figure_ | Content |
| --- | --- | --- |
| 1 | 1 | Model and predicted-KL attribution |
| 2, 3 | 2a–d, 3a–b | Sampling and feature diagrams |
| 4 | 7a, 7b | Compartment and regional masks |
| 5, 6 | 4, 5 | KL and OARSI confusion matrices |
| 7 | 6 | Nine preselected knees |
| S1, S2 | S1, S2 | Supplementary confusion matrices |

## Checks specific to this edition

- Table II compares model size, input size and performance within model groups.
  Table III and S6 compare each feature within cohort and model group.
- Table IV uses native coverage and unmodified five-fit means. The direction
  symbols use unrounded paired limits. S4 gives the intervals and common coverage.
- Table V uses four metrics on all grades. S5 gives the paired comparisons,
  KL 2–4 means and per-fit valid knee counts. The same valid knees are used
  across methods for a given metric and fit.
- Table VI uses anatomical minus Grid41. The last panel uses mean feature QWK.
  S2 uses three new loss-weight refits per fold. The primary analyses retain P0.
- S7 shows the six joint-model feature QWK differences before rounding.
- Figures 5, 6, S1 and S2 pool counts across fits before row normalization.
  The sensitivity table below S1 uses separate fit matrices instead.
- Figure 1 uses the Joint example in column six of Figure 7. The wider crop
  includes all 74 landmarks with two rounded native patch widths on each side.
  Intensity windowing and all pixels in the shared view agree with Figure 7.
  The classifier still receives the same 41 patches. Tiles 12, 15 and 37
  (one-based) show the first fit. For whole knees in Figures 1 and 7, smoothing
  and final peak scaling follow five-fit averaging for display only.
- Keep the grouped SVG and the figure1 directory private. The three overview
  font roles use regular, bold and italic faces of the same family.

Run `bash scripts/reporting/check_publication.sh` for a portable smoke test.
For the full test suite, set `KNEEOA_SPLIT_DIR` to the restored QC v2 protocol
as above, then run `PYTHONPATH=src python -B -m unittest discover -s tests -v`.
Five protocol tests require those private split files. CUDA parity requires compatible hardware. A clean checkout
alone cannot reproduce the clinical results or the selected images.

## Author regression report

After rendering with the original fonts and libraries, compare the complete build
with the separate reference CSVs and the frozen author project. This check reads
the existing files and prints aggregate counts and maximum absolute errors.

```bash
PYTHONPATH=src python tools/check_paper.py --numbers "$numbers" --reference "$reference" \
  --assets "$assets" --proof "$proof"
```

For the Phase 16G proof expect 30 CSVs (2,737 rows and 21,511 numeric cells),
16 table fragments and 14 figure PDFs. Every included asset must match byte for byte.

Use [independent reproduction](reproduction.md) for newly trained models.
A numerical input with a `refit` root is restricted to refit statistics, tables
and matrices. To certify the locked results, use the original numerical inputs,
the approved images and typography and both `--reference` and `--proof` checks.
