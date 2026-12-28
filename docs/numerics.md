# Numerical exports from retained study runs

The [publication commands](publication.md) can run all eight stages and consume their verified outputs without changing training, predictions or saved attributions.

Copy [the example](numerics.example.json) to a private location. Paths resolve relative
to that JSON. Set KNEEOA_SPLIT_DIR to the restored QC v2 directory. Run from the
repository root with the study's evaluation and HiResCAM dependencies. Keep the
configuration, input archives and generated directory outside the checkout.

```bash
export PYTHONPATH="$PWD/src"
for stage in kl oarsi cohort loss grid coverage quantus geometry
do
  python -m kneeoa.numerics "$stage" --config "$config" --out "$out" || exit 1
done
python -m kneeoa.numerics verify --complete --out "$out"
```

Each stage writes a fresh directory. A manifest marks successful completion.
Verification checks aggregate file integrity. For internal regression checks add
`--reference "$reference"` to compare every field to the separately held CSVs
identified by the SHA-256 inventory. Absolute tolerance is 1e-10 at full precision.
The reference files are optional and never supply calculated values.

| Stage | Private inputs and scope |
|---|---|
| kl | OAI and MOST five-fold archives under each model path. Use selected P0 for the two single MIL tasks. The three-seed run from 05ee3dc contains complete.json and seed21, seed42, seed84 and ensemble exports. The single DenseNet121 and Tiulpin 2018 entries use seed 42. |
| oarsi | Both H5 files, KL stage inputs, MOST OARSI run directories with run.json and five test predictions. Also supply joint_a_F.npz and joint_b_F.npz in the Tiulpin 2020 directory and s21_F.npz, s42_F.npz and s84_F.npz in most_seeds. F is 1 through 5. Each member file contains ids and logits keyed by head. |
| cohort | Both H5 files, QC v2 splits and completed oarsi aggregates. The modal predictor describes the observed cohort. |
| loss | Three weight directories with training inventories, checkpoints and histories from aaed8f2. The original P0 joint run checks the splits, class weights and normalization. Only the new refits contribute to the validation statistics. |
| grid | Grid41 archive from 7bf239d and the two original P0 archives. |
| coverage | Verified clean maps and native anatomy outputs from the HiResCAM workflow. Evaluates the same masks on shared pixels without changing the original map scales. |
| quantus | Completed perturbation blocks, clean predictions and Quantus stage outputs. Validity is paired per knee, fit and metric. Per-fit indices 0 through 4 denote fits 1 through 5. |
| geometry | Numerical anatomy cache. Width is nominal image-plane width per film. Overlap is the fraction of each knee's patch union appearing more than once. |

The numerical reader checks the underlying HiResCAM stage and clean hashes independently
of figure or TeX files. Original H14 release verification still checks its complete report.
These commands do not run training, inference, perturbations or manuscript compilation.
The legacy manuscript builder remains a separate historical proof.

For a separate loss sensitivity training run on prepared data, the opt-in entry is
`python -m kneeoa.methods.ours.ablation_loss_weight --h5 "$oai" --out "$new_run"`.
Its short validation table contains KL measures. The loss stage above exports all
seven heads. Refit outcomes may vary across runs. Keep the primary P0 archives separate.

## Statistics for the revised paper

The reference inventory covers 30 aggregate CSVs. The four inferential stages
use 10,000 paired participant draws per comparison. KL and grid use seed
20261216, coverage uses 20261225 and Quantus uses 20261217. The original
2,000-draw H14 report remains reproducible through its historical entry point.
Publication analysis reads the verified clean maps and perturbation scores.
It recomputes paired intervals with the same five fits and case selection.

For the post hoc sensitivity analysis under Figure S1, the KL stage exports
kl_confusion_by_fit, kl_grade_weights, kl_by_fit and kl_summary as CSVs.
For each fit and model multiply every MOST reference-grade row by its OAI
test proportion divided by its MOST proportion. Preserve the within-row
prediction mix and all knees. Recompute both QWK marginals, score each
weighted matrix and then average across the five fits. Table II and the
displayed confusion matrices retain the observed grade distributions.
