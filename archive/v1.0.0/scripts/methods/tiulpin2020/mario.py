"""Prepare job-local extras without replacing the Joint environment's CUDA build."""

import importlib
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

EXTRAS = {
    "solt": "0.1.7",
    "pretrainedmodels": "0.7.4",
    "safetensors": "0.8.0",
    "munch": "4.0.0",
    "six": "1.17.0",
}


def extras(job):
    target = job / "packages"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=job) as tmp:
            stage = Path(tmp) / "packages"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--target",
                    str(stage),
                    *(f"{p}=={v}" for p, v in EXTRAS.items()),
                ],
                check=True,
            )
            stage.rename(target)
        # PYTHONPATH may have cached a miss before the staged directory existed.
        importlib.invalidate_caches()
    sys.path.insert(0, str(target))
    for name, expected in EXTRAS.items():
        if version(name) != expected:
            raise RuntimeError(f"Expected {name}=={expected} under {target}")


def weights(folder):
    from kneeoa.methods.tiulpin2020.model import WEIGHTS, sha

    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in WEIGHTS.items():
        dest = folder / f"{name}.safetensors"
        if not dest.exists():
            url = f"https://huggingface.co/smp-hub/{name}.imagenet/resolve/main/model.safetensors"
            print("Downloading ImageNet weights for", name)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / dest.name
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "30",
                        "-o",
                        str(stage),
                        url,
                    ],
                    check=True,
                )
                if sha(stage) != expected:
                    raise ValueError(f"Unexpected ImageNet download for {name}")
                stage.rename(dest)
        if sha(dest) != expected:
            raise ValueError(f"Unexpected checksum for existing file {dest}")
        print(name, expected)


def main():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one available CUDA device")
    print(
        sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name()
    )
    for env in ("KNEEOA_OAI_H5", "KNEEOA_MOST_H5"):
        if not Path(os.environ[env]).is_file():
            raise FileNotFoundError(os.environ[env])
    job = Path(os.environ["JOB"])
    extras(job)
    import pretrainedmodels

    from kneeoa.methods.tiulpin2020.dataset import augmentation

    augmentation()
    print(
        "Backbones available:",
        pretrainedmodels.se_resnet50.__name__,
        pretrainedmodels.se_resnext50_32x4d.__name__,
    )
    if sys.argv[1] == "all":
        weights(Path(os.environ["WEIGHTS"]))


if __name__ == "__main__":
    main()
