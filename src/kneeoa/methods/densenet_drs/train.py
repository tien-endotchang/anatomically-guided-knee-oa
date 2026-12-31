#!/usr/bin/env python
"""Five-fold training for the DenseNet-DRS baselines on the shared QC v2 folds.

For each fold: train for 75 epochs (Adam 1e-3, weight decay 1e-4, lr x0.95
every 5 epochs, batch 64, cross-entropy) and keep the first epoch with the best
validation accuracy, as the paper does. Decisions that differ from the paper are listed in
docs/densenet_drs.md.

Files per fold, in <out>/fold{n}/:
    settings.json   model, fold, config, split hashes, device
    history.jsonl   one line per epoch: seconds, lr, train loss/acc, validation acc/f1/kappa
                    (the terminal shows one progress bar per fold; the numbers are here)
    best.pt         best-accuracy weights with the same identity
    complete.json   written last: fold time in seconds and best.pt SHA256; inference uses only complete folds

With --skip-complete, folds already finished with the same settings are skipped;
a partial or different fold directory stops the run.

    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.densenet_drs.train --roi "$ROI_DIR/oai" --model densenet121 --seed 21
"""
import argparse
import hashlib
import json
import random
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
from kneeoa.evaluation.classification import score
from kneeoa.methods.staging import staged_directory

from . import custom_models, debug
from .dataset import fold_datasets

SEED = 42
STUDY = dict(epochs=75, selection="val_acc", batch_size=64, seed=SEED, lr=1e-3, weight_decay=1e-4,
             step_size=5, gamma=0.95)

MODELS = {
    "densenet121": lambda *, for_training=True: custom_models.densenet121_model(
        num_class=5, use_pretrained=for_training
    ),
    "antonycnn": lambda *, for_training=True: custom_models.AntonyCnn(num_classes=5),
}


# ---------------------------------------------------------------- helpers

def model_key(model, seed):
    """Seed 42 keeps the plain name (densenet121); other seeds get densenet121_seed21."""
    return model if seed == SEED else f"{model}_seed{seed}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def check_finite(tensor, what, context):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{context}: non-finite {what}")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    """Write once: fails if the file already exists."""
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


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


# ---------------------------------------------------------------- one epoch

def train_one_epoch(model, loader, criterion, optimizer, device, bar):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        check_finite(loss, "loss", "training")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
        bar.update(1)
    return loss_sum / total, correct / total


@torch.inference_mode()
def validate(model, loader, device):
    """Shared accuracy, weighted F1 and QWK on the whole validation fold."""
    model.eval()
    truth, preds = [], []
    for x, y in loader:
        logits = model(x.to(device))
        check_finite(logits, "outputs", "validation")
        preds += logits.argmax(1).cpu().tolist()
        truth += y.tolist()
    return score(np.array(truth), np.array(preds))


# ---------------------------------------------------------------- one fold

def fit(roi, protocol, fold, identity, path, workers, device):
    cfg = identity["config"]
    set_seed(cfg["seed"])   # reseed per fold, so a single fold can be rerun alone

    # Data: shared fold, training augmentation only on the training set.
    train_data, val_data = fold_datasets(roi, fold, protocol)   # a --sample cache keeps local knees only
    train_loader = DataLoader(train_data, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=workers, generator=torch.Generator().manual_seed(cfg["seed"]))
    val_loader = DataLoader(val_data, batch_size=cfg["batch_size"], num_workers=workers)

    # Model and optimizer as in the paper.
    model = MODELS[identity["model"]]().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["step_size"], gamma=cfg["gamma"])

    path.mkdir(parents=True, exist_ok=False)   # never train into an existing fold
    write_json(path / "settings.json", dict(identity, workers=workers, torch=torch.__version__, device=str(device)))

    # One green bar per fold over all training batches. Through tee tqdm cannot see
    # the terminal, so the width comes from COLUMNS (set by the shell scripts) and is
    # capped at 100; a wider line would wrap and print a new line on every refresh.
    width = min(shutil.get_terminal_size((80, 24)).columns, 100) - 1
    name = f"{identity['model']} fold {fold}"
    bar = tqdm(total=cfg["epochs"] * len(train_loader), desc=f"{name} ep 0/{cfg['epochs']}",
               ncols=width, colour="green", mininterval=1,
               bar_format="{desc} {percentage:3.0f}%|{bar}| {remaining}")
    best_acc = -float("inf")
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, bar)
        scheduler.step()
        val = validate(model, val_loader, device)

        record = dict(epoch=epoch, seconds=round(time.time() - epoch_start, 1),
                      lr=lr, train_loss=train_loss, train_acc=train_acc,
                      validation={k: v if np.isfinite(v) else None for k, v in val.items()})
        with open(path / "history.jsonl", "a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")

        # Paper: best validation accuracy. Ties keep the earliest epoch.
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            torch.save(dict(identity, selection=record, state_dict=model.state_dict()), path / "best.tmp")
            (path / "best.tmp").replace(path / "best.pt")
        bar.set_description_str(f"{name} ep {epoch}/{cfg['epochs']} best acc {best_acc:.2f}")

    bar.close()
    seconds = round(time.time() - start, 1)
    write_json(path / "complete.json", dict(epochs=cfg["epochs"], seconds=seconds,
                                            sha256=file_hash(path / "best.pt")))
    print(f"{identity['model']} fold {fold}: {seconds / 60:.1f} min ({seconds / cfg['epochs']:.1f} s/epoch); "
          f"five folds take about {5 * seconds / 3600:.1f} h", flush=True)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--roi", type=Path, required=True, help="OAI ROI cache from preprocessing")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=range(1, 6))
    p.add_argument("--epochs", type=int, default=STUDY["epochs"])
    p.add_argument("--batch-size", type=int, default=STUDY["batch_size"])
    p.add_argument("--debug", action="store_true", help="local sample cache: default output densenet_drs_debug")
    p.add_argument("--skip-complete", action="store_true", help="skip folds already finished with the same settings")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, help="default: $KNEEOA_RUNS/densenet_drs/<model key>/kl/train")
    args = p.parse_args()

    device = torch.device(args.device)
    record_environment(str(device), sys.argv[1:])
    protocol = load_protocol()
    base = debug.RUNS_DEBUG if args.debug else RUNS / "densenet_drs"
    out = args.out or base / model_key(args.model, args.seed) / "kl" / "train"
    cfg = dict(STUDY, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)

    for fold in args.folds:
        train_ids, val_ids, _ = fold_ids(protocol, fold)
        identity = dict(model=args.model, fold=fold, config=cfg, roi=str(args.roi),
                        protocol_sha256=digest(protocol),
                        train_ids_sha256=digest(list(train_ids)), val_ids_sha256=digest(list(val_ids)))
        if args.skip_complete and fold_complete(out / f"fold{fold}", identity):
            print(f"Skipping complete fold {fold}: {out / f'fold{fold}'}", flush=True)
            continue
        with staged_directory(out / f"fold{fold}") as work:
            fit(args.roi, protocol, fold, identity, work, args.workers, device)
            if not fold_complete(work, identity):
                raise RuntimeError(f"Missing completed fold {fold}")


if __name__ == "__main__":
    main()
