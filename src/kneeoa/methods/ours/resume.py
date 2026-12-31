"""Training identity, local device history and verified fold boundaries."""

import torch

from .p0 import read, sha
from .p0_fit import dump, restore_rng, utc


def require_training_gpu():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one visible CUDA device for study training")


def fixed(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing run differs at {path}. Original files preserved.")
    else:
        dump(path, data)


def bind_training(root, stamp):
    """Call under the run lock. The physical card may change within one GPU model."""
    path = root / "identity.json"
    previous = read(path) if path.exists() else {}
    if "gpu_uuid" in previous and stamp["gpu"] is not None:
        # Preserve the exact spec of older folds without relabeling their hardware.
        stamp = dict(stamp, gpu_uuid=previous["gpu_uuid"])
    fixed(path, stamp)
    if stamp["gpu"] is None:
        return stamp, None

    uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    current = str(uuid) if uuid is not None else None
    history = root / "training_devices"
    history.mkdir(exist_ok=True)
    last = max(history.glob("*.json"), default=None)
    prior = read(last)["gpu_uuid"] if last else previous.get("gpu_uuid")
    index = int(last.stem) + 1 if last else 1
    record = dict(started_utc=utc(), gpu_uuid=current, previous_gpu_uuid=prior,
                  gpu=stamp["gpu"], torch=stamp["torch"], cuda=stamp["cuda"])
    dump(history / f"{index:08d}.json", record)
    if prior and prior != current:
        print("Training GPU UUID changed:", prior, "->", current, flush=True)
    return stamp, current


def verify(directory, spec):
    manifest = read(directory / "verified.json")
    files = manifest["files"]
    actual = {f.name for f in directory.iterdir() if f.name != "verified.json"}
    if (manifest["spec"] != spec or actual != set(files)
            or any(sha(directory / k) != v for k, v in files.items())):
        raise ValueError(f"Fold integrity failure: {directory}")
    return manifest


def restore_fold(folder, spec, fold):
    verify(folder, spec)
    restore_rng(torch.load(folder / f"rng_fold{fold}.pt", weights_only=True, map_location="cpu"))


def finish_fold(tmp, folder, spec, uuid):
    files = {v.name: sha(v) for v in tmp.iterdir()}
    if f"rng_{folder.name}.pt" not in files:
        raise ValueError(f"Missing RNG state: {folder.name}")
    dump(tmp / "verified.json", dict(spec=spec, files=files, gpu_uuid=uuid))
    verify(tmp, spec)
    tmp.rename(folder)


def check_prefix(root, count, *, exported=False):
    """A later fold used the RNG state of every preceding fold."""
    missing = False
    for fold in range(1, count + 1):
        path = root / f"fold{fold}"
        if not path.exists():
            if exported:
                raise ValueError(f"Missing source fold for existing training export: {path}")
            missing = True
        elif missing:
            raise ValueError(f"Missing earlier fold before {path}")
