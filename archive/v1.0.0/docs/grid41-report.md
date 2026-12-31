# Historical Grid41 placement report

For new training see [Grid41](../../../docs/grid41.md). For the revised paper see [Table VI and Table S7](../../../docs/publication.md).
The S10–S13 references below apply to the earlier standalone report only.

The two grid models were trained on the dedicated experiment branch at
7bf239dae8b176dc249ac59e43618deb3856054f using the P0 plans from 2a700c3.
These are historical identifiers. Use [the integrated training entry point](../../../docs/grid41.md) for a new run on the same QC v2 split.

In the full private manuscript config, set the optional key `grid41` to the
unpacked grid result root containing P0_kl_s42 and P0_kl_oarsi_s42. Keep the
usual anatomical Ours model paths. The main builder checks the original P0
archive. Grid comparisons additionally pin both sets of test inventories
and the grid training inventories, verify their files and recompute all metrics.
No grid H5 or new inference is required. See docs/manuscript.md for the command.
The [HiResCAM release](hirescam.md) supplies Table V and S1–S9 before the Grid41 tables.
Without the key, the previous review remains unchanged.

The main float is tables/Table_VI.tex. Grid41_text.tex gives candidate wording.
Tables S10 through S13 are separate floats under supplementary/. Include the
floats directly with the existing table counters. csv/Grid41*.csv contains the
scores, per-fold values, paired contrasts and recall. QWK, F1, accuracy and
recall are scaled by 100. MAE is in grades. The frozen grid comparison always
uses 10,000 paired participant draws with seed 20261216, independent of the
legacy two-task review flags. Individual intervals resample participants with
observed labels. The macro, interaction and simultaneous analysis share draws
across all participants and mask missing observations per outcome. This analysis
concerns the fixed OAI test cohort only.
