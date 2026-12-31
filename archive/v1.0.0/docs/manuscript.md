# Historical review builder

This page describes the earlier proof and its S1–S13 numbering. Use the [publication workflow](../../../docs/publication.md) for the revised manuscript and Tables S1–S7 and Figures S1–S2.

First generate and verify the [HiResCAM release](hirescam.md). In a copy of the existing private review configuration, set the single field `"hirescam": "path/to/hirescam-output"` and omit `anatomy`, `pre_bn`, `quantus` and `figure6`. Keep the existing classification, MOST and optional Grid41 settings. Resolve relative paths against the configuration file. The full builder verifies the new manifest, OAI input and Scheme C identity and preserves Tables I to III and VI and Figures 4 and 5.

Run the existing command with a fresh output path. Set KNEEOA_SPLIT_DIR to the private QC v2 split directory.

    bash scripts/reporting/manuscript.sh --config runs/manuscript.local.json --out runs/combined

The standalone review includes the full attribution Methods and references. The combined classification proof includes the results, interpretation and example-selection notes. Use the standalone Methods and bibliography when editing the manuscript body. The new supplementary tables occupy S1 to S9, leaving Grid41 S10 to S13 in place.

## Inputs and dependencies

Use Python 3.11 with requirements/evaluation.txt and scipy 1.17.1. The architecture
test also uses requirements/ours.txt. Set KNEEOA_SPLIT_DIR to the private QC v2
directory. The optional review compiler uses Tectonic with cached packages only.
The manuscript source needs graphicx, amsmath, amssymb and geometry. Set
the graphics search path to figures/ and supplementary/ when embedding floats.

From the repository root, with the environment active, run

    bash scripts/reporting/manuscript.sh --config runs/manuscript.local.json --out runs/manuscript

Use a fresh output directory for every attempt. Add --no-pdf to skip Review.pdf
while keeping the TeX and vector figures. Keep the config, predictions, images
and all output private. Paths in the JSON are relative to its directory or absolute.

    {
      "oai": "oai_v00_with_oarsi.h5",
      "most": "MOST_M00_knee_patches_16_100.h5",
      "hirescam": "hirescam-output",
      "models": {
        "tiulpin2018/kl": "scheme_c/results/ensemble/tiulpin2018/kl",
        "tiulpin2020/kl": "tiulpin2020/kl",
        "tiulpin2020/kl_oarsi": "tiulpin2020/kl_oarsi",
        "ours/kl": "ours/kl",
        "ours/kl_oarsi": "ours/kl_oarsi"
      }
    }

Omit `hirescam` and `grid41` for the classification-only proof. The builder rejects archived explanation settings to prevent mixed releases. See [P0](../../../docs/p0.md) for the verified prediction layout.

The five entries above are required. Ours tasks share a parent. Each model must
provide oai/ and most/ with metrics.json and exactly test_pred_fold1.npz through
test_pred_fold5.npz. Use the selected ensemble directories, never a single member.
The caller is responsible for the method identity and matching run revisions.
The evaluator validates the cohort, labels, task, prediction format and reported
scores. Relative file hashes are in provenance.json. A missing provenance file
means the build did not finish.

Use hcgn/kl, densenet_drs/antonycnn/kl and densenet_drs/densenet121_drs/kl
for the three additional baselines. HCGN uses fixed-order batches of eight.
Graph LayerNorm shares statistics across nodes in the batch, so changing batch
composition can change predictions. Preserve the archived order for reproduction.
The model_stats modules and tests check architecture counts without pretrained weights.
Tiulpin 2018 uses 595,077 parameters per seed and 1,785,231 per three-seed fold.

## Methods and scope

* Table I is rebuilt from the two H5 files against frozen label fingerprints. Each cohort heading counts unique participants after removing the knee side suffix. Grade rows count knees. Missing is specific to each feature, while NA marks an undefined grade. The standalone PDF is distribution/table_i.pdf.
* Tables II and III use arithmetic means and population SD in percent,
  with bold QWK at displayed precision. Table II lists the number of networks per fold, their combined parameter count excluding buffers, and the FP32 shape and KiB per knee. MOST omits repeated specifications. In csv/models.csv each member contributes
  its own parameter count. Input KiB is the product of the tensor dimensions
  times four divided by 1024. The two patches of the 2018 model share weights.
  Ours and 2018 totals are tested against model constructors. The two 2020
  joint components follow tests/test_tiulpin2020.py. Recheck after model changes.
* By default, Table III reports the number of graded knees per feature on the fixed OAI test set. The evaluator verifies IDs and labels before masking -999 per task. Grade zero remains eligible. Counts must agree across both joint models and all five folds.
* Figures 4 and 5 pool OAI confusion counts before row normalization. Only
  the respective feature's -999 labels are excluded. An absent grade is blank
  in CSV and shown with a dash in the PDF. Counts include five fits per knee.
* statistics/ reports raw QWK units, joint minus KL only, for Ours. The two-sided
  paired t test is descriptive because folds share test participants and training
  data overlap. A constant difference has no reported test. The percentile
  interval resamples participants within each dataset, jointly for both knees
  and all ten prediction vectors. It conditions on the trained models.
  Defaults are --draws 10000 and --seed 20261216.
* The verified [HiResCAM output](hirescam.md) supplies Table IV, Figure 6B, Figure 7, Table V, Tables S1–S9 and the Figure S1 display control. All three model families explain the predicted KL logit. The manuscript builder copies verified files without running any models.

Run the integration tests with `PYTHONPATH=src python -m unittest discover -s tests -p 'test_hirescam_integration.py'`.

## Combined revision review

To include Table III-B, first rebuild the reviewed aggregate files using the
[local MPS reporting command](most-oarsi.md) with the original OAI Table III
and the two approved prediction folders. Keep the folders and the resulting
table directory private. Use the same manuscript command above with these
additional keys in the full config, adjusting paths relative to that config.

    {
      "most_oarsi": {
        "table": "verified_most",
        "ours": "ours_joint_most",
        "tiulpin2020": "tiulpin_joint_mps"
      },
      "grid41": "grid_results"
    }

Both options are independent. Omitting most_oarsi keeps OAI-only Table III.
Omitting grid41 skips Table VI and S10–S13. [Grid41](grid41-report.md)
requires the complete HiResCAM output through S9. Its 10,000 draws
and seed 20261216 are recorded separately from the paired KL settings.

The builder checks the frozen aggregate files, both run manifests, the ten
prediction files and their KL references. It compares Table III-A with the
current OAI rows before installing the two-cohort CSV and complete table*
float (label tab:oarsi-both). Include tables/Table_III.tex once with graphicx.
The original table remains available as Table_III_OAI under csv/ and tables/.
The statistics directory includes MOST_folds.csv (fractions), diagnostics.csv,
KL_replay.csv and CPU_boundary.csv. Table III scores are percentages.
Table II, results.json and the original KL figures retain the archived results.

The approved Tiulpin MPS run differed from the archived CUDA KL decisions
in three of 26,880 predictions. No fold passed strict probability replay.
The CPU audit covers selected cases only. No CUDA OARSI equivalence is assumed.
The builder reads verified results without running either model. Inspect
provenance.json for the most_oarsi and grid41 settings, input digests and
final output hashes. Keep the config, run files and generated review out of Git.
