# Environments

Run these commands from the repository root using Python 3.11. The environments can be on separate machines.

```bash
python3.11 -m venv .venv-ours
.venv-ours/bin/python -m pip install -r requirements/ours.txt
python3.11 -m venv .venv-evaluation
.venv-evaluation/bin/python -m pip install -r requirements/evaluation.txt
```

Activate with `source .venv-ours/bin/activate` or `source .venv-evaluation/bin/activate`.
Every shell script accepts an explicit interpreter through `PY`. For example,
`PY=.venv-evaluation/bin/python bash scripts/evaluation/classification.sh --help`.
The evaluator imports no model code. Only Table I needs h5py. Figure 5 uses Matplotlib.

The pins describe the local reference installation. The original server's exact CUDA and package versions have yet to be confirmed.
For GPU training install a matching CUDA build of torch and torchvision and check the resolved versions before starting.
The Ours script defaults to `DEVICE=cuda` and exercises the device before training.
Use `DEVICE=cpu` for local CPU execution. The script records the interpreter, packages, Git revision, stage and device in
`$KNEEOA_RUNS/environment/`. Keep these records private. Training configuration, seed and split are saved alongside the checkpoints.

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

## Mario launchers

From a clean checkout on Mario, choose one command in the repository root.
These wrappers use local data paths and record the revision and log in the job directory.
Keep previous jobs separate when changing revisions. For other systems use the method guides.

| Method | Command | Job under `runs/` |
| --- | --- | --- |
| Ours | `bash -e command_ours.txt` | `ours_final_qcv2/` |
| Tiulpin 2018 | `bash -e command_tiulpin2018.txt` | `tiulpin2018_scheme_c_v2/` |
| Tiulpin 2020 | `bash -e command_tiulpin2020.txt` | `tiulpin2020_scheme_c/` |
