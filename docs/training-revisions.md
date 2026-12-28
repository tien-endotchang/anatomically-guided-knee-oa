# Training evidence for the revised study

The hashes below identify the authors' private study history. They document
the original fits and are not required checkouts. All commands in the
[study workflow](reproduction.md) use the current source tree. A new run
records its own commit. The [publication workflow](publication.md) verifies
the revised manuscript independently of the public commit identifier.

| Model or comparison | Training revision | Fits |
| --- | --- | ---: |
| Anatomical KL and Joint, seed 42 | `2a700c3dc7c328e119a32d4c08e6a03ead63912e` | 10 |
| Same tasks, seeds 21 and 84 | `05ee3dc5dbe705cb4fe95e32334ccd20f824e242` | 20 |
| Grid41, seed 42 | `7bf239dae8b176dc249ac59e43618deb3856054f` | 10 |
| HCGN | `510be6e76affbb405074ffc15529bd57b3c9b4d6` | 5 |
| AntonyCNN and DenseNet121 | `fabb692f8443c9e918f19fda89598e02d7796bb1` | 20 |
| Tiulpin 2020 | `b4eb654cc8a547b1f54aa5934d847ca4a15d06d7` | 15 |
| Tiulpin 2018 | `cd15829f0d623c4433c086f295fe2077fcafe65c` | 15 |
| Loss-weight sensitivity, three new refits per fold | `aaed8f2010e97e0585b6aaed2260db8318ea66ba` | 15 |

All 95 primary and placement fits share the OAI QC v2 participant protocol.
The extra 15 fits contribute only to validation in Table S2. The ensemble
reuses the primary seed-42 models. Archived evidence consists of the fold
lists and completion records for our models, and training and validation
ID digests for HCGN, AntonyCNN, DenseNet121 and Tiulpin 2020. For Tiulpin
2018 we checked the split, seed, fold and training code. Separate per-loader
ID digests were unavailable.

The two [P0 templates](../experiments/p0) are the resolved P0 entries from
`knee_study.knee_plans()` at the original revision. They include aggregate
training-fold class counts and weights. The historical `source_config` and
`output` strings are metadata used to verify the plan digest. Neither string
selects a file to load or a destination for a new run.

## Loss-weight sensitivity

Follow [P0 setup](p0.md) to obtain the OAI H5 and restore QC v2. Use a separate
output directory for all three refits. From the repository root run

```bash
PYTHONPATH=src python -m kneeoa.methods.ours.ablation_loss_weight \
  --h5 "$KNEEOA_OAI_H5" --out /path/to/private/loss-refits \
  --weights 1.0 0.5 0.2 --epochs 200 --device cuda
```

The three five-fold runs change only the feature loss multiplier and destination.
Each uses seed 42, masked labels, per-knee validation and the best mean validation
QWK over all seven heads. Keep the primary Joint checkpoint separate, even at
weight 0.5. The launcher's validation CSV summarizes KL only. Table S2 comes from
the [loss stage](numerics.md), using the unrounded validation metrics for all
heads and the population SD across folds. The original paper verification
also checks normalization and class weights against the primary Joint run.

## Model accounting

The [baseline guides](baselines.md) retain the training entry points used for
the comparisons. The tests below instantiate all nine single networks without
pretrained weights and check Table II, including the five ensemble configurations.
Each parameter tensor counts once within a network. The FP32 input size per knee
excludes localization and intermediate activations. Run in the publication
environment with the model dependencies installed.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_training_protocols.py
```

The full test suite includes five private cohort checks in `tests/test_oai.py`.
Set `KNEEOA_SPLIT_DIR` to the restored QC v2 directory before running
`PYTHONPATH=src python -m unittest discover -s tests -v`. The CUDA perturbation
test also needs a CUDA device. For an asset check without any study data run
`bash scripts/reporting/check_publication.sh` instead.
