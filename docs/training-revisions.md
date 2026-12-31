# Training records and participant separation

We trained **95 networks** for the main comparisons and Grid41, plus
**15 additional networks** for the loss-weight analysis in Table S2.
We count one training run per network per fold. Ensembles reuse these
networks.

## OAI participant split

We held out 1,794 OAI knees from 902 participants for testing in all
five folds. We divided the remaining 7,150 knees from 3,602 participants
into five folds by participant, stratified by KL grade. Each development
knee entered validation once.

The [split checks](../src/kneeoa/data/cv_protocol.py) stop execution
if any participant appears in more than one of the training, validation
and test sets within a fold. All five folds passed these checks.
Our [primary training code](../src/kneeoa/methods/ours/p0_fit.py) and
[loss-weight training code](../src/kneeoa/methods/ours/train_k_fold.py)
read the training and validation knee IDs directly from the verified
fold lists.

## Training records for the reported results

The available training records for each model were consistent with the
verified OAI fold assignments. The table lists the records we checked
and the corresponding training commits from our private study archive.

For an [independent reproduction](reproduction.md), use the current
checkout. New training runs record their own Git revision.

| Model or comparison | Archived commit | Runs | Records checked |
| --- | --- | ---: | --- |
| Our KL-only and joint models, seed 42 | `2a700c3dc7c328e119a32d4c08e6a03ead63912e` | 10 | Fold lists and completion records |
| Our KL-only and joint models, seeds 21 and 84 | `05ee3dc5dbe705cb4fe95e32334ccd20f824e242` | 20 | Fold lists and completion records |
| Grid41, KL-only and joint, seed 42 | `7bf239dae8b176dc249ac59e43618deb3856054f` | 10 | Fold lists and completion records |
| HCGN | `510be6e76affbb405074ffc15529bd57b3c9b4d6` | 5 | Training and validation ID hashes |
| AntonyCNN (one seed) and DenseNet121 (three seeds) | `fabb692f8443c9e918f19fda89598e02d7796bb1` | 20 | Training and validation ID hashes |
| Tiulpin 2020, KL-only, joint A and joint B | `b4eb654cc8a547b1f54aa5934d847ca4a15d06d7` | 15 | Training and validation ID hashes |
| Tiulpin 2018 | `cd15829f0d623c4433c086f295fe2077fcafe65c` | 15 | Split file, settings and training code |
| Loss-weight sensitivity, Table S2 | `aaed8f2010e97e0585b6aaed2260db8318ea66ba` | 15 | Fold lists and validation records |

For Tiulpin 2018, all 15 records contained the expected split protocol
hash, fold number and seed. Separate hashes of the training and validation
IDs were unavailable. We therefore also checked how the
[training code](../src/kneeoa/methods/tiulpin2018/scheme_c.py) passed
the knee IDs for each fold to the trainer.

## Reconstruct the study split

Using the [public split index](../manifests/oai/split_index.csv) and the
original ordered OAI data, we reconstructed the five folds. The training,
validation and test lists matched the saved lists for our seed-42 KL-only
and joint models exactly.

To reconstruct the split and check participant separation, follow
[step 3 of the input guide](inputs.md#3-restore-the-oai-split).
These checks require compatible OAI data and can run without trained weights.

<details>
<summary>How to interpret the primary training templates</summary>

The two [P0 templates](../experiments/p0) specify the settings for our
seed-42 models, including class counts and weights for each training fold.
We created these templates before training, so they retain
`"state": "planned"` and `"training_commit": null`. The `experiment_base`
field identifies the earlier code used to prepare the plan. For a new run,
look in each task's `train/config.json` for the actual `git_commit` and
`settings_sha256`. To check the latter, pass the parsed contents of
`settings.json` to [`digest`](../src/kneeoa/data/cv_protocol.py).

The historical `source_config` and `output` fields are part of the
[template integrity check](../src/kneeoa/methods/ours/p0_study.py).
New runs use the input and output paths you supply.

</details>

## Loss-weight sensitivity

For Table S2, we fixed the KL loss weight at 1.0 and varied the weight
assigned to each OARSI head (0.2, 0.5 or 1.0). We kept all other settings
fixed, including seed 42 and the five OAI folds. We trained all 15 networks
separately from the main comparison, including the five with an OARSI
weight of 0.5.

A missing grade excluded only that knee's contribution to the corresponding
head. In each fold, we selected the checkpoint with the highest unweighted
mean validation QWK across all seven heads. Table S2 reports validation
results only.

The `loss` stage of the [full workflow](reproduction.md) trains models at
all three weights. To run this experiment separately, follow the
[primary model setup](p0.md#train-and-evaluate-on-oai) for the OAI HDF5 file
and split. Run from the repository root with one visible CUDA device and a
new private output directory.

```bash
PYTHONPATH=src python -m kneeoa.methods.ours.ablation_loss_weight \
  --h5 "$KNEEOA_OAI_H5" --out "$HOME/kneeoa-private/loss-refits-01" \
  --weights 1.0 0.5 0.2 --epochs 200 --device cuda
```

If interrupted, repeat the same command. Each weight starts from seed 42.
The [resume code](../src/kneeoa/methods/ours/loss_resume.py) checks the
completed folds and restores their random states before the next fold.
Keep the hidden `.resume-weight_*` directories with the run. The final
`weight_*` directory appears only after all five folds finish. An older
partial export without saved random states cannot resume within a weight.

The training command writes `validation_table.csv`, which summarizes KL
performance only. To reproduce all columns of Table S2, run the
[loss analysis](../src/kneeoa/numerics/loss.py) in the
[numerical workflow](numerics.md). For a standalone experiment, set
`loss` in a private copy of the numerical configuration to the directory
given by `--out`. Keep the primary joint model from the same study available
for the normalization and class weight checks.

The analysis reads the unrounded validation metrics for all seven heads
and writes the five-fold means and population SDs to `loss/loss_summary.csv`
under the numerical output directory.

## Parameter counts and input sizes

Table II reports grading parameters and input sizes for nine single models
and five ensembles. Parameter counts exclude BoneFinder and non-parameter
buffers. We count shared parameters once per network and sum the parameter
counts of all ensemble members.

Input size assumes 32-bit floating-point values (4 bytes each). We count a
shared ensemble input once and exclude intermediate activations. For example,
our 41 grayscale patches of 16 × 16 pixels require
`41 × 16 × 16 × 4 / 1,024 = 41 KiB` per knee.

To verify the parameter counts and input sizes used in Table II, activate
the [publication environment](environments.md#cpu-checks) and
[restore the HCGN source files](hcgn.md#restore-the-study-files). The
[tests](../tests/test_training_protocols.py) build all nine single models
without pretrained weights and check all 14 configurations. They require
no study data or trained checkpoints.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_training_protocols.py
```

## Full test suite

<details>
<summary>Setup and command</summary>

Set `KNEEOA_SPLIT_DIR` to the directory containing the
[restored OAI split](inputs.md#3-restore-the-oai-split) to include the
five split checks in [test_oai.py](../tests/test_oai.py). The CUDA
perturbation test requires a compatible GPU.

Use the [publication environment](environments.md#reactivate-an-environment) with the
[HCGN source files](hcgn.md#restore-the-study-files) restored.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

For checks without study data, see the [CPU tests](../README.md#cpu-check).

</details>
