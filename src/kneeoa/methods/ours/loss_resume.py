"""Resume Table S2 at a verified fold boundary inside each loss weight."""

import fcntl
import shutil
from pathlib import Path
from tempfile import mkdtemp

import torch

from kneeoa.data.cv_protocol import digest
from kneeoa.methods.staging import staged_directory

from . import train_k_fold as training
from .p0 import sha
from .p0_fit import rng_snapshot
from .resume import bind_training, check_prefix, finish_fold, require_training_gpu, restore_fold, verify


def train_weight(config, protocol, destination):
    cuda = torch.device(config.DEVICE).type == "cuda"
    if cuda:
        require_training_gpu()
    root = destination.parent / (".resume-" + destination.name)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if training.complete_run(config, destination):
            return
        stamp, uuid = bind_training(root, dict(
            config=vars(config), h5_sha256=sha(Path(config.H5_FILE)),
            torch=str(torch.__version__), cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name() if cuda else None,
        ))
        count = protocol["n_folds"]
        check_prefix(root, count)
        training.seed_run(config)
        # The next fold continues the stream of the previous one within this weight.
        folds = []
        for f in range(1, count + 1):
            folder = root / f"fold{f}"
            spec = digest([stamp, f])
            if folder.exists():
                restore_fold(folder, spec, f)
                print("Verified, skipping", destination.name, f, flush=True)
            else:
                tmp = Path(mkdtemp(prefix=f".partial-fold{f}-", dir=root))
                training.fit_fold(config, protocol, tmp, f - 1)
                torch.save(rng_snapshot(cuda), tmp / f"rng_fold{f}.pt")
                finish_fold(tmp, folder, spec, uuid)
            folds.append((folder, spec))

        # Keep the flat training inventory and the analysis inputs unchanged.
        with staged_directory(destination) as work:
            training.initialize(config, protocol, work)
            for folder, spec in folds:
                for name in verify(folder, spec)["files"]:
                    if not name.startswith("rng_"):
                        shutil.copyfile(folder / name, work / name)
            training.finish_run(config, work)
