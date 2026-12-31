# Reproduce the positive HiResCAM manuscript

Use the numerical stages below for the current study. The standalone report and figures here reproduce the earlier review. Follow the [publication workflow](../../../docs/publication.md) to build the current author assets from the same caches.

The current experiment explains **each fit's clean predicted KL class** for KL-only, Joint and the three-member Tiulpin 2018 Scheme C comparator. The joint model retains its auxiliary training task. All primary explanations target KL. The code uses the fixed OAI QC v2 test cohort of 902 participants and 1,794 knees. No model is trained by this workflow.

## Prepare a private environment

Use Python 3.11 with the locked dependencies in `requirements/quantus.txt`. Use `python3` from the same virtual environment throughout. The optional PDF step uses Tectonic with its cached LaTeX resources. The example below assumes a POSIX shell in the repository root.

```bash
python3 -m venv .venv-hirescam
source .venv-hirescam/bin/activate
python3 -m pip install -r requirements/quantus.txt
mkdir -p runs
cp docs/hirescam.example.json runs/hirescam.local.json
```

Edit the six data and model paths in the local JSON. The seventh path, `selection`, is required for figures and manuscript reports only. Relative paths resolve against that file. Store all inputs and outputs privately and keep the output directory separate from the inputs.

| Key | Required input |
|---|---|
| dicom | The 902 baseline bilateral DICOMs named with the participant ID and .dcm extension |
| points | Per-knee 74-point BoneFinder files with the same side suffix as the protocol |
| h5 | OAI H5 with OARSI grades, patch ordering and reference patches for pixel validation |
| splits | Frozen QC v2 splits.json and cv_folds.json |
| ours | P0 parent containing kl and kl_oarsi with verified training and inference inventories. Preserve the training directories or their symlink targets |
| scheme | Scheme C root containing fold1 through fold5, seeds 21/42/84 and the ensemble report |
| selection | For `figures`, `report` and `all` only. The private approved nine-line selected.txt in the Figure 7 column order (source file Figure_6.pdf), with Unix line endings |

The H5 supplies the grades and an independent consistency check. All model inputs are reconstructed from DICOM and landmarks. The code verifies the split, SOP uniqueness, image identity, labels, patch content, training files and selected cases. The nine examples were selected previously for correct ensemble decisions in all three models. No image-appearance ranking is performed.

## Scheme C and the attribution target

[Scheme C](../../../docs/tiulpin2018.md#single-model-and-ensemble) is the paired single-network and ensemble reproduction of Tiulpin 2018. Each of five training folds has three independently trained networks with seeds 21, 42 and 84. The single-network comparison uses the seed-42 member of each trio. The manuscript uses the ensemble. Within a fold, sum the three KL logit vectors, apply softmax for probabilities and select the highest-scoring KL class. Use that same target for each member, rectify its map and average the three maps. This yields five fold-specific maps per knee. Never pool all 15 networks to choose one target.

The original Scheme C launcher still exports its own Grad-CAMs. The manuscript reconstructs the inputs, loads the same checkpoints and computes its own positive HiResCAMs. The final branch features feed global average pooling and a linear classifier, so spatial gradients are constant within each channel. The original autograd implementation is an independent test of the analytic HiResCAM result at that layer. The nonlinear attention aggregator in the MIL networks does not have this property.

## Run the pipeline

```bash
config=runs/hirescam.local.json
out=runs/hirescam
device=cpu
bash command_explainability.sh all --config "$config" --out "$out" --device "$device"
bash command_explainability.sh verify --out "$out"
```

Choose `mps` on a compatible Mac or `cuda` on an appropriate NVIDIA installation for Quantus. The CPU determines the targets and the maps for anatomical analysis on every platform. The full perturbation run is expensive. To test a new host in stages, use the same paths and device throughout.

```bash
for stage in prepare hirescam pilot anatomy figures quantus report
do
  bash command_explainability.sh "$stage" --config "$config" --out "$out" --device "$device" || break
done
```

- `prepare` rebuilds both input geometries and validates every knee.
- `hirescam` writes five complete fit exports. No fold is treated as a separate person.
- `pilot` runs one complete perturbation block per model from the first fit in a separate cache.
- `anatomy` projects maps on the source grid and calculates Table IV and its sensitivity analyses.
- `figures` renders the selected knees and the earlier review’s unsmoothed scoring example.
- `quantus` scores all fits. A separate process must not write to the same output directory concurrently.
- `report` checks stage bindings and aggregate files before generating the tables, text and review. With `--no-pdf`, compile Review.tex separately after restoring the TeX packages.
- `verify` checks the complete declared output set and its hashes. It does not require private checkpoints.

The clean files and perturbation blocks support restart after interruption. Use a new output directory when changing the model, data, device, method or numerical implementation. The manifest contains hashes of code, environment versions, input identities and artifacts. All intermediate arrays, subject keys and target-level scores belong under `private/`. Keep medical images and figure panels within the approved study environment. Do not commit the output tree.

To regenerate the numerical analyses without any selected images, omit the `selection` key and run `prepare`, `hirescam`, `anatomy` and `quantus`. The pilot is optional. Add the selection path before running `figures` and `report`.

The [cache fingerprints](../../../docs/../src/kneeoa/explainability/fingerprint.py) include the relevant computation files and numerical dependencies for each stage. Clean keys bind the prepared inputs, checkpoints, implementation and CPU inference. Perturbation blocks also bind the device, clean fold and random sampling code. The report checks the implementation and output hashes of each stage. After a code change, use a new directory for affected cached inputs or perturbations. Archived artifacts can still be checked with `verify` independently of the current checkout.

## Methods and display

Positive HiResCAM multiplies each activation by its spatially corresponding gradient of the target logit, sums over channels and takes the positive part. The 41-patch MIL graph uses the post-BN, pre-ReLU layer with full attention gradients. For the two 10 by 10 Tiulpin branches followed by global average pooling and linear classification, each spatial gradient equals its channel weight divided by 100. Each fit sums three members' logits and averages their rectified maps. The MIL implementation uses each spatial gradient directly. Tests compare it with the spatially averaged alternative.

Table IV uses each model's own support. After projection and overlap averaging, each fit has one whole-knee peak. The original analysis averages these five scaled maps. Supplementary Mean and Max divide that average by its own spatial mean or maximum, including covered zeros. Neither tables nor statistical comparisons use display smoothing.

The manuscript’s Figure 7 (display B), rendered as `figures/Figure_6.pdf`, applies a Gaussian filter to the five-fit mean on the radiograph grid and scales each resulting knee-model map by its peak. Sigma is (rounded source patch width minus one) divided by eight. The A display control uses the original five-fit mean. The selection counts are audited independently. Selection does not limit the table cohorts.

Table V uses only sparseness, probability faithfulness, average sensitivity at 0.005 and cross-class SSIM. Both models' input geometries retain D2 random streams in groups of 15, including the tail. Each knee-fit has 100 masks of 256 or 816 input positions filled with the fold mean, ten uniform noise draws, and four alternate KL maps. The clean target stays fixed under masks and noise. The valid set per fit and metric is shared by all three models. Equal-weight fit means and their population SD are reported for all grades, KL 2 to 4 pooled, and each of these three grades. The standalone historical report uses 2,000 participant resamples conditional on trained models. The [publication analysis](../../../docs/numerics.md) recomputes the paired intervals for Tables IV, S4 and S5 with 10,000 draws from these same scores. The current paper places the visual examples in Figure 7 and the anatomical masks in Figure 4.

A local CPU-versus-MPS audit of the prior 902-image replay found 19 MIL knee-fits with a maximum pixel difference above 0.02. The checks retain these observations, log the count and maxima in V_targets.csv, and reject MIL discrepancies above 0.05 per pixel or 0.03 relative L2 over a knee. Both Tiulpin limits are 0.0001. These are empirical checks for the verified implementation. The separate release comparison below tests the actual numerical estimates. Inspect a failed check before changing any threshold.

## Reading the numerical exports

Table IV uses native coverage on the radiograph grid. The line through landmarks 18 and 55 divides medial and lateral pixels. JSN compares the two side grades. OS compares the sum of femoral and tibial osteophyte grades on each side. Each difference is medial minus lateral. Exclude missing grades and tied sides per compartment endpoint. Regional tests include zero grades and exclude missing grades for the corresponding feature. In OSFL, OSFM, OSTL and OSTM, F/T indicates femur/tibia and L/M indicates lateral/medial. JSNL and JSNM use the lateral and medial joint spaces. See [the geometry implementation](../../../docs/../src/kneeoa/explainability/geometry.py) for the distance bands and overlap rules.

| Statistics file | Unit and interpretation |
|---|---|
| Table_IV.csv | One row per grade group and endpoint. Columns identify model and original, mean or max scaling. Values are Spearman correlations. |
| IV_model_differences.csv | Correlation for model A minus model B within an endpoint and scaling rule |
| IV_scaling.csv | Correlation difference for the indicated pair of scaling rules within a model |
| Table_V.csv and Table_V_folds.csv | Five-fit summary and fit-specific means, with shared finite knee counts |
| V_model_differences.csv | Paired differences in the mean measure, model A minus model B |
| V_targets.csv | Target matches and backend map differences per model and fit |
| Figure_6_selection.csv and display_check.csv | Selection counts, display peaks and smoothing widths for the nine columns |

## Standalone review outputs and checks

The numbering below belongs to the earlier standalone report. Use the [current inventory](../../../docs/../src/kneeoa/publication/inventory.py) for the manuscript.

| Output | Contents |
|---|---|
| Review.pdf and Review.tex | Standalone figures, tables, methods, interpretation and supplements |
| tables/ | Table IV, Table V and text for the combined manuscript |
| figures/ | Figure 6B and Figure 7 in PDF and 600 dpi PNG with captions |
| supplementary/ | S1 to S3 by-grade anatomy, S4 by-grade Quantus, S5 to S8 scaling, S9 paired intervals and Figure S1 showing the A display control |
| manuscript/ | Methods, results, discussion, selection notes and bibliography |
| statistics/ | Aggregate estimates, fold summaries, paired intervals, target and display checks |
| manifest.json | Protocol, inputs, code and output integrity checks |

The new Table V and all its supplementary views contain the same four primary measures. This release is exploratory because attribution methods were examined on the test set.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_hirescam*.py'
PYTHONPATH=src python3 scripts/evaluation/check_hirescam.py --out "$out" --reference "$PRIOR_902_REPLAY"
```

The optional second command needs the private reference directory with the earlier CSV exports. It checks 288 correlations, the model and scaling differences, 60 Quantus means and SDs, 300 fold means and all valid counts. The full review builder accepts the single `hirescam` field described in [manuscript.md](manuscript.md).

For the full cleanup regression, add `--previous` with the earlier verified HiResCAM release and the pair `--combined` and `--baseline` with the new and original full manuscript directories. The latter require both MOST and Grid41. The check compares image files and numerical results, verifies that the integrated proof uses the same HiResCAM assets, and compares the 35 classification and ablation artifacts against the original release. Use the same rendering environment for byte comparisons. The combined PDF and the timestamped Table I PDF are checked separately by rendering.
