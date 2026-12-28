"""Paired seeds, fold-local normalization and validation-only model selection."""

import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.data.cv_protocol import PORTABLE_SHA256, digest
from kneeoa.evaluation.cohorts import HEADS

from .dataset import Knees
from .model import CONFIGS, WEIGHTS, Grader, loss, predictions, sha, start_epoch
from .preprocessing import write_json


def epoch_pass(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    losses = []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            value = loss(model(x.to(device)), y.to(device))
            if not torch.isfinite(value):
                raise FloatingPointError("Non-finite loss")
            if optimizer is not None:
                value.backward()
                optimizer.step()
            losses.append(value.item())
    if not losses:
        raise ValueError("Empty loader")
    return sum(losses) / len(losses)


def train(
    folder,
    config,
    weights,
    inputs,
    labels,
    train_ids,
    val_ids,
    stats,
    device,
    workers,
    smoke=False,
):
    if {k[:-2] for k in train_ids} & {k[:-2] for k in val_ids}:
        raise ValueError("Patient overlap")
    identity = dict(
        config=config,
        train=digest(train_ids),
        validation=digest(val_ids),
        protocol_sha256=PORTABLE_SHA256,
        stats=stats,
        smoke=smoke,
        seed=42,
        imagenet=WEIGHTS[CONFIGS[config]],
    )
    folder.mkdir(parents=True, exist_ok=True)
    best_path = folder / "best.pt"
    report = folder / "training.json"
    if report.exists():
        record = json.loads(report.read_text())
        if record["identity"] != identity or record["sha256"] != sha(best_path):
            raise ValueError("Inconsistent completed training run")
        return record
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    model = Grader(config, weights).to(device)
    train_loader = DataLoader(
        Knees(inputs, train_ids, labels, stats, train=True),
        batch_size=2 if smoke else 32,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(42),
        num_workers=workers,
    )
    val_loader = DataLoader(
        Knees(inputs, val_ids, labels, stats),
        batch_size=4 if smoke else 128,
        num_workers=workers,
    )
    best = float("inf")
    optimizer = None
    history = []
    for epoch in range(1, 4 if smoke else 21):
        optimizer = start_epoch(model, epoch, optimizer)
        train_loss = epoch_pass(model, train_loader, device, optimizer)
        val_loss = epoch_pass(model, val_loader, device)
        log = dict(
            epoch=epoch,
            lr=[g["lr"] for g in optimizer.param_groups],
            train_loss=train_loss,
            val_loss=val_loss,
            updates=len(train_loader),
        )
        print(folder.name, config, log, flush=True)
        history.append(log)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            temp = folder / "next.pt"
            torch.save(
                dict(identity=identity, epoch=epoch, model=model.state_dict()), temp
            )
            temp.replace(best_path)
    record = dict(
        identity=identity,
        history=history,
        epoch=best_epoch,
        sha256=sha(best_path),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write_json(report, record)
    return record


@torch.inference_mode()
def infer(folder, record, inputs, keys, labels, device, workers, *, batch_size=None):
    path = folder / "best.pt"
    if sha(path) != record["sha256"]:
        raise ValueError("Checkpoint changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != record["identity"] or saved["epoch"] != record["epoch"]:
        raise ValueError("Wrong checkpoint")
    model = Grader(saved["identity"]["config"])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    ds = Knees(inputs, keys, labels, saved["identity"]["stats"])
    batches = []
    for x, _ in DataLoader(
        ds, batch_size=batch_size or (4 if saved["identity"]["smoke"] else 32), num_workers=workers
    ):
        batches.append({h: z.cpu() for h, z in model(x.to(device)).items()})
    return {h: torch.cat([b[h] for b in batches]) for h in batches[0]}


def arrays(keys, labels, dataset, logits, other=None):
    result = {"ids": np.array(keys)}
    for h, prob in predictions(logits, other).items():
        if dataset == "most" and h != "kl":
            continue
        if not torch.isfinite(prob).all() or len(prob) != len(keys):
            raise ValueError("Invalid predictions")
        result["true_" + h] = np.array([labels[k][HEADS.index(h)] for k in keys])
        result["prob_" + h] = prob.numpy()
        result["pred_" + h] = prob.argmax(1).numpy()
    return result
