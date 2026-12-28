# Baseline reproduction guides

Use the same [frozen cohorts and evaluation](experiments.md) for every comparison.
Each method has its own environment, preprocessing and training instructions.
The [prediction format](output_format.md) lists the model names used by the shared evaluator.

| Method | Main comparison | Additional outputs |
|---|---|---|
| [HCGN](hcgn.md) | Single KL model | Preserve the evaluation order and batch size |
| [AntonyCNN and DenseNet121](densenet_drs.md) | Single KL models | DenseNet121-DRS also uses three seeds |
| [Tiulpin et al. (2018)](tiulpin2018.md) | Within-fold KL ensemble of seeds 21, 42 and 84 | Seed 42 alone. Scheme C retains the original Grad-CAM reproduction |
| [Tiulpin and Saarakkala (2020)](tiulpin2020.md) | SE-ResNet-50 for KL only and a two-backbone ensemble for KL + OARSI | Both joint models evaluated separately |

## Local paths

Use a Git checkout. Set absolute paths before launching a method. Activate its
[Python environment](environments.md) and select one allocated GPU. For wrappers that use `PY`, set it again
after each environment change. Keep the same private `KNEEOA_SPLIT_DIR` for all methods. The following paths illustrate the defaults
for the shell launchers. Point them at your own authorized data.

```bash
export PY="$(command -v python3)"
export KNEEOA_SPLIT_DIR="${KNEEOA_SPLIT_DIR:-$HOME/kneeoa-private/splits}"
export KNEEOA_OAI_H5="$HOME/kneeoa-data/oai.h5"
export KNEEOA_MOST_H5="$HOME/kneeoa-data/most.h5"
export OAI_ROOT="$HOME/kneeoa-data/oai"
export OAI_IMAGES="$OAI_ROOT/V00"
export OAI_POINTS="$OAI_IMAGES/bonefinder_pts"
export MOST_ROOT="$HOME/kneeoa-data/most"
```

The MOST baseline launchers expect `preprocess_Knee_Radiographs` and
`preprocess_Points_Knee_Radiographs` under `MOST_ROOT`. See each method's
guide for crop settings, weights and directory details. Run [HCGN setup](hcgn.md#restore-the-study-files)
before using that model. For new primary fits use [P0](p0.md).
`command_ours.txt` is retained for the earlier running-BN comparison only.
The name Mario in a guide refers to the original lab machine. Prefer the
portable method runners and set `CUDA_VISIBLE_DEVICES` to one allocated device.
Use these launchers for Tiulpin 2020. Invoking its internal training module directly without the variables above can select the original server defaults.

## Score saved predictions

Run the shared evaluation from the repository root after generating predictions.
Set `KNEEOA_RUNS` to the directory containing the method folders.

```bash
bash scripts/evaluation/classification.sh --models tiulpin2020/kl tiulpin2020/kl_oarsi --check
```

For Tiulpin 2018, evaluate each variant separately. Set `JOB` to the study directory containing `runs/scheme_c`.

```bash
for variant in ensemble single; do
    bash scripts/evaluation/classification.sh --check --models tiulpin2018/kl \
        --runs "${JOB:?}/runs/scheme_c/results/$variant" --out "$JOB/evaluation/$variant"
done
```

See the [main method](../README.md) for Ours.
