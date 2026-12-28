# Environments

Run these commands from the repository root using Python 3.11. The environments can be on separate machines.

```bash
python3.11 -m venv .venv-ours
.venv-ours/bin/python -m pip install -r requirements/ours.txt
python3.11 -m venv .venv-evaluation
.venv-evaluation/bin/python -m pip install -r requirements/evaluation.txt
```

Activate the relevant environment in your shell, for example
`source .venv-ours/bin/activate`. Check `command -v python3` after switching.
The primary model, comparison, explanation and publication entry points
run `python3` from the active environment. Set `PY` only for launchers that
explicitly read it. Use `python -m pip check` to inspect dependencies.

## Devices and training

The pins record the local reference environment. Exact versions on the
original GPU server have not all been confirmed. For training, install CUDA
builds of PyTorch and torchvision compatible with the pins and the host driver.
Use one visible GPU and check it before a long run.

```bash
export CUDA_VISIBLE_DEVICES=0
python - <<'PYTHON'
import torch
import torchvision
print(torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
PYTHON
```

| Command | Device |
| --- | --- |
| `bash scripts/check_cpu.sh` | CPU, synthetic data and publication dependencies |
| `bash scripts/methods/ours_p0.sh check --out "$out"` | CPU, prepared OAI file and study split |
| `bash scripts/methods/ours_p0.sh train --out "$out"` | Exactly one visible CUDA GPU |
| Primary `test-oai` and `test-most` | CUDA if available, otherwise CPU |
| `command_reproduce.sh --device` | Controls MOST member inference and Quantus. Training still requires CUDA. Clean HiResCAM runs on CPU. |

The [primary launcher](p0.md) records the training revision, split digest,
device and PyTorch version in `identity.json` under the private output folder.
Its device selection is independent of the older `DEVICE` shell variable.

## Method-specific environments

For [Tiulpin 2018](tiulpin2018.md) use requirements/tiulpin2018.txt. This method
uses torch without torchvision or external weights. Its runner accepts --device and
--workers and records the environment for training, inference and smoke tests.
For a legacy OAI file with uncertain OARSI coding, first make a private copy. With no active readers, run
`python tools/add_oarsi.py --h5 /path/to/copy.h5 --labels /path/to/kxr_sq_bu00.txt` once in the Ours environment.
The tool replaces the supplied file. Freshly prepared files do not require this step.

When integrating another method, add its tested dependencies in `requirements/<method>.txt` and runner in
`scripts/methods/<method>.sh`. Keep preprocessing and checkpoint loading in `src/kneeoa/methods/<method>/`.
Document Python, torch, torchvision, CUDA and any external weights for each validated combination.

For [Tiulpin 2020](tiulpin2020.md) use an isolated Python 3.11 environment with
`requirements/tiulpin2020.txt`. Match torch and torchvision builds to the host CUDA runtime.
The legacy SOLT distribution depends on opencv-python. Keep a single OpenCV installation.

## Historical server launchers

Mario was the original training server. These launchers document its setup.
These wrappers use local data paths and record the revision and log in the job directory.
Keep previous jobs separate when changing revisions. For new runs, follow the [primary model](p0.md) and [baseline](baselines.md) guides. The historical `command_ours.txt` uses running BatchNorm statistics. The paper uses per-knee BatchNorm.

| Method | Command | Job under `runs/` |
| --- | --- | --- |
| Ours | `bash -e command_ours.txt` | `ours_final_qcv2/` |
| Tiulpin 2018 | `bash -e command_tiulpin2018.txt` | `tiulpin2018_scheme_c_v2/` |
| Tiulpin 2020 | `bash -e command_tiulpin2020.txt` | `tiulpin2020_scheme_c/` |
