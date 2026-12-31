#!/usr/bin/env python
"""Five-fold training for the HCGN baseline (CN-Ti 384) on the shared QC v2 folds.

For each fold: train for 140 epochs (about the paper's 100,000 iterations at
batch 8) with the authors' recipe: SGD with Nesterov momentum 0.9, weight decay
1e-3, learning rate 1e-4 for the ConvNeXt backbone and 1e-3 for the GAT, FT and
head layers, label smoothing 0.1, and the learning rate divided by 10 when
validation accuracy has not improved for 10 epochs. Keep the first epoch with
the best validation accuracy, the authors' criterion (they used the test set).
Decisions that differ from the paper are listed in
docs/hcgn.md.

Files per fold, in <out>/fold{n}/:
    settings.json   model, fold, config, split hashes, device
    history.jsonl   one line per epoch: seconds, lr, train loss/acc, validation acc/f1/kappa
                    (the terminal shows one progress bar per fold; the numbers are here)
    best.pt         best-accuracy weights with the same identity
    complete.json   written last: fold time in seconds and best.pt SHA256; inference uses only complete folds

With --skip-complete, folds already finished with the same settings are skipped;
a partial or different fold directory stops the run.

    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.hcgn.train_k_fold --roi "$ROI_DIR/oai"
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, fold_ids, load_protocol
from kneeoa.environment import record as record_environment
from kneeoa.methods.staging import staged_directory

from . import debug
from .dataset import fold_datasets
from .train import ARCH, SEED, STUDY, build_model, file_hash, set_seed, train_one_epoch, validate, write_json


def fold_complete(path, identity):
    """True if path holds a finished fold with the same settings; raises if it holds anything else."""
    if not path.exists():
        return False
    try:
        done = json.loads((path / "complete.json").read_text())
        settings = json.loads((path / "settings.json").read_text())
        if file_hash(path / "best.pt") == done["sha256"] and all(settings[k] == v for k, v in identity.items()):
            return True
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        pass
    raise FileExistsError(f"Incomplete or different fold kept at {path}. Check its log, then move it aside.")


# ---------------------------------------------------------------- one fold

def fit(roi, protocol, fold, identity, path, workers, device, pretrained=True):
    cfg = identity["config"]
    set_seed(cfg["seed"])   # reseed per fold, so a single fold can be rerun alone

    # Data: shared fold, training augmentation only on the training set.
    train_data, val_data = fold_datasets(roi, fold, protocol)
    if len(train_data) < cfg["batch_size"] or not len(val_data):   # only possible with a --sample cache
        raise ValueError(f"Fold {fold}: too few local knees. Run python -m kneeoa.methods.hcgn.debug")
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=workers, generator=torch.Generator().manual_seed(cfg["seed"]))
    val_loader = DataLoader(val_data, batch_size=cfg["batch_size"], num_workers=workers)

    # Model and optimizer as in the authors' train.py: two learning rates, SGD, label smoothing.
    model = build_model(pretrained).to(device)
    backbone = {id(p) for p in model.backbone.parameters()}
    groups = [dict(params=list(model.backbone.parameters()), lr=cfg["cnn_lr"]),
              dict(params=[p for p in model.parameters() if id(p) not in backbone], lr=cfg["lr"])]
    optimizer = torch.optim.SGD(groups, momentum=cfg["momentum"], nesterov=True,
                                weight_decay=cfg["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    # The authors divide both rates by 10 after 7,500 steps without a better test accuracy
    # (about 10 epochs here). Here: validation accuracy; threshold=0 keeps their strict
    # "better than best" rule.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg["plateau_factor"], patience=cfg["plateau_patience"],
        threshold=0)

    path.mkdir(parents=True, exist_ok=False)   # never train into an existing fold
    write_json(path / "settings.json", dict(identity, workers=workers, torch=torch.__version__, device=str(device)))

    # One green bar per fold over all training batches. Through tee tqdm cannot see
    # the terminal, so the width comes from COLUMNS (set by the shell scripts) and is
    # capped at 100; a wider line would wrap and print a new line on every refresh.
    width = min(shutil.get_terminal_size((80, 24)).columns, 100) - 1
    name = f"hcgn fold {fold}"
    bar = tqdm(total=cfg["epochs"] * len(train_loader), desc=f"{name} ep 0/{cfg['epochs']}",
               ncols=width, colour="green", mininterval=1,
               bar_format="{desc} {percentage:3.0f}%|{bar}| {remaining}")
    best_acc = -float("inf")
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        lr = [g["lr"] for g in optimizer.param_groups]   # [backbone, GAT/FT/head]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, bar)
        val = validate(model, val_loader, device)
        scheduler.step(val["acc"])

        record = dict(epoch=epoch, seconds=round(time.time() - epoch_start, 1),
                      lr=lr, train_loss=train_loss, train_acc=train_acc,
                      validation={k: v if np.isfinite(v) else None for k, v in val.items()})
        with open(path / "history.jsonl", "a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")

        # Keep the earliest epoch with the best validation accuracy, as the authors' train.py.
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            torch.save(dict(identity, selection=record, state_dict=model.state_dict()), path / "best.tmp")
            (path / "best.tmp").replace(path / "best.pt")
        bar.set_description_str(f"{name} ep {epoch}/{cfg['epochs']} best acc {best_acc:.2f}")

    bar.close()
    if not np.isfinite(best_acc):
        raise ValueError(f"{path}: no finite validation accuracy")
    seconds = round(time.time() - start, 1)
    write_json(path / "complete.json", dict(epochs=cfg["epochs"], seconds=seconds,
                                            sha256=file_hash(path / "best.pt")))
    print(f"hcgn fold {fold}: {seconds / 60:.1f} min ({seconds / cfg['epochs']:.1f} s/epoch); "
          f"five folds take about {5 * seconds / 3600:.1f} h", flush=True)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--roi", type=Path, required=True, help="OAI ROI cache from preprocessing")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=range(1, 6))
    p.add_argument("--epochs", type=int, default=STUDY["epochs"])
    p.add_argument("--batch-size", type=int, default=STUDY["batch_size"])
    p.add_argument("--debug", action="store_true", help="local --sample cache: write to hcgn_debug")
    p.add_argument("--skip-complete", action="store_true", help="skip folds already finished with the same settings")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, help="default: $KNEEOA_RUNS/hcgn/kl/train")
    args = p.parse_args()

    device = torch.device(args.device)
    record_environment(str(device), sys.argv[1:])
    protocol = load_protocol()
    base = debug.RUNS_DEBUG if args.debug else RUNS / "hcgn"
    out = args.out or base / "kl" / "train"
    cfg = dict(STUDY, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)

    for fold in args.folds:
        train_ids, val_ids, _ = fold_ids(protocol, fold)
        identity = dict(model="hcgn", arch=ARCH, fold=fold, config=cfg, roi=str(args.roi),
                        protocol_sha256=digest(protocol),
                        train_ids_sha256=digest(list(train_ids)), val_ids_sha256=digest(list(val_ids)))
        if args.skip_complete and fold_complete(out / f"fold{fold}", identity):
            print(f"Skipping complete fold {fold}: {out / f'fold{fold}'}", flush=True)
            continue
        print(f"\n===== hcgn fold {fold}/5 =====", flush=True)
        with staged_directory(out / f"fold{fold}") as work:
            fit(args.roi, protocol, fold, identity, work, args.workers, device)
            if not fold_complete(work, identity):
                raise RuntimeError(f"Missing completed fold {fold}")


if __name__ == "__main__":
    main()
