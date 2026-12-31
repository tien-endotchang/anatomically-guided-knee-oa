# Choose a Python environment

Use **Python 3.11** and Bash. Run commands from the repository root.
You can [check the software on CPU](#cpu-checks) on Linux or macOS without
study data. For training, use a Git checkout and [one CUDA GPU](#devices-and-training).

## Environments by task

For the [full study](reproduction.md), we recommend **five environments**.
Use the publication environment for steps 1–2 and 4–5. It already includes
the packages in `ours.txt`, `evaluation.txt` and `quantus.txt`. In step 3,
use one environment per [baseline family](#baseline-environments), then
[reactivate the publication environment](#reactivate-an-environment).

For a single task, choose one row. The directory names are examples.

| Task | Environment | Requirements |
| --- | --- | --- |
| [CPU checks](#cpu-checks), main study workflow, [numerical results](numerics.md) or [tables and figures](publication.md) | `.venv-publication` | [publication.txt](../requirements/publication.txt) |
| [Prepare OAI and MOST](inputs.md), train and evaluate [our models](p0.md), or run the [ensembles](p0.md#three-seed-ensemble), [Grid41](grid41.md) and [loss-weight experiments](training-revisions.md#loss-weight-sensitivity) | `.venv-ours` | [ours.txt](../requirements/ours.txt) |
| [Recompute grading metrics](experiments.md#individual-model-checks) from saved five-fold predictions | `.venv-evaluation` | [evaluation.txt](../requirements/evaluation.txt) |
| Run [standalone HiResCAM and Quantus](hirescam.md#archived-models) with existing checkpoints and study inputs | `.venv-hirescam` | [quantus.txt](../requirements/quantus.txt) |

Our models save [scores](output_format.md#verify-saved-metrics) during evaluation.
For a separate check with `classification.sh`, use the evaluation or publication
environment. Both include Matplotlib for the OAI confusion matrices.

### Baseline environments

Run the [baseline studies](baselines.md#run-the-four-baseline-studies) in any order.
Use a separate environment for Tiulpin 2018 because `opencv-python-headless`
and the other baselines' `opencv-python` both provide `cv2`.

| Baseline | Environment | Requirements | Before training |
| --- | --- | --- | --- |
| HCGN | `.venv-hcgn` | [hcgn.txt](../requirements/hcgn.txt) | [Restore the source files](hcgn.md#restore-the-study-files) and check [ImageNet weights](hcgn.md#pretrained-weights). |
| AntonyCNN, DenseNet121 and DenseNet121-DRS | `.venv-densenet` | [densenet-drs.txt](../requirements/densenet-drs.txt) | Prepare [DenseNet121 ImageNet weights](densenet_drs.md#pretrained-weights) for training only. |
| Tiulpin 2018 | `.venv-tiulpin2018` | [tiulpin2018.txt](../requirements/tiulpin2018.txt) | [Check the inputs](tiulpin2018.md#before-training). Training starts from scratch. |
| Tiulpin 2020 | `.venv-tiulpin2020` | [tiulpin2020.txt](../requirements/tiulpin2020.txt) | [Prepare both sets of ImageNet weights](tiulpin2020.md#prepare-the-imagenet-weights). |

## Install the dependencies

Create each environment once, using the directory and requirements file
from your row. If you plan to train, [choose a compatible CUDA build](#training-with-cuda)
before installing the requirements.

### CPU checks

Install the publication dependencies or [reactivate an existing installation](#reactivate-an-environment).

```bash
python3.11 -m venv .venv-publication
source .venv-publication/bin/activate
export PY="$(command -v python3)"
python -m pip install -r requirements/publication.txt
python -m pip check
```

Test the analysis and publication tools on synthetic data without HCGN.

```bash
bash scripts/reporting/check_publication.sh
```

For the [full CPU suite](../README.md#cpu-check), [restore the three HCGN files](hcgn.md#restore-the-study-files)
separately. Run the tests in a clean checkout without private split files.
Keep Git on your `PATH`. The baseline launcher tests create their own
temporary Git repositories to check revision and local change detection.

```bash
python3 tools/setup_hcgn.py --check
bash scripts/check_cpu.sh
```

Expect `OK`. The full suite skips tests that require private splits or CUDA.

### Training with CUDA

Use `.venv-publication` for the full study or `.venv-ours` for
[our models alone](p0.md#train-and-evaluate-on-oai). The same installation
steps apply to each baseline. This example uses HCGN.

```bash
python3.11 -m venv .venv-hcgn
source .venv-hcgn/bin/activate
export PY="$(command -v python3)"
```

Select a PyTorch build compatible with your CUDA driver. The training
environments specify `torch==2.15.0` and, except for Tiulpin 2018,
`torchvision==0.29.2`. If you use a separate CUDA package index, install
those builds first. Then run the following commands.

```bash
python -m pip install -r requirements/hcgn.txt
python -m pip check
```

After `pip check` verifies dependencies, [check GPU access](#devices-and-training)
in the same shell.

### Reactivate an environment

After the four baselines, return to the publication environment. For other
environments, substitute the directory from the [task table](#environments-by-task).

```bash
source .venv-publication/bin/activate
export PY="$(command -v python3)"
"$PY" --version
```

The primary model and full study scripts use the active `python3`.
The baseline and evaluation scripts read `PY`, which can still point to the
previous environment. Reset it after every activation as shown above.

## Devices and training

Keep the GPU allocation set by your scheduler. If you manage GPU allocation
yourself, select one available GPU before running the check below. For
example, run `export CUDA_VISIBLE_DEVICES=0` if GPU 0 is available to you.

For baseline training, also [check the input paths](baselines.md#check-the-active-environment).

```bash
python3 - <<'PY'
import sys
import torch

print("Python", sys.executable)
print("PyTorch", torch.__version__)
print("CUDA", torch.version.cuda)
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    sys.exit("Training requires one visible CUDA GPU.")
print("GPU", torch.cuda.get_device_name(0))
PY
```

| Step | Device |
| --- | --- |
| Data preparation, split verification, [`grid-check`](reproduction.md#check-grid41-before-training) and `ours_p0.sh check` | CPU |
| Training our models, the additional ensemble members, Grid41, loss-weight variants and the four baseline families | One CUDA GPU |
| [Primary MIL evaluation](p0.md#grading-device-and-verification), [ensemble members](p0.md#three-seed-ensemble) and [Grid41](grid41.md#train-and-evaluate-on-oai) | `--mil-inference-device auto` uses CUDA when available, otherwise CPU. Set `cpu` or `cuda` to select a device. |
| Joint [MOST checkpoint checks](most-oarsi.md#inference-checks) | The device recorded for each model. Tiulpin 2020 requires CUDA. |
| [Quantus perturbations](hirescam.md#measure-attribution-and-run-quantus) | `cpu`, `cuda` or `mps` |
| HiResCAM on unperturbed inputs, statistical analysis, tables and figures | CPU |

The `--quantus-device` option in `command_reproduce.sh` controls only
Quantus perturbations and defaults to `cpu`. Keep the same CUDA build and
GPU available for the Tiulpin 2020 checks in the publication environment.
[Resume a run](reproduction.md#resume-an-interrupted-run) with the same setting recorded in `job.json`.
See [MOST device comparisons](most-oarsi.md#kl-predictions-across-devices) for the original study.

## Training records

The requirements list package versions used for local checks with Python 3.11.
Some differed on the training server, including [OpenCV for Tiulpin 2020](tiulpin2020.md#input-preparation).
We could not confirm every original version. The Python 3.12 entries in
`quantus.txt` document an earlier environment. Use Python 3.11 for the full study.

The [primary training script](../src/kneeoa/methods/ours/p0_study.py) saves
the Git revision, input and split checksums, PyTorch and CUDA versions and
GPU model in `identity.json`. On rescheduling, request the same model and
keep the CUDA environment unchanged. A different physical GPU UUID is
recorded in `training_devices/` and does not prevent [fold recovery](p0.md#resume-training).
Keep both records with the checkpoints and predictions.
