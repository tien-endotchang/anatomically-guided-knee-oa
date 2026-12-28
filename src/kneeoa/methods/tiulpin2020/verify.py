"""Read-only audit of all 15 fits and 40 prediction files."""

import json
import os
from pathlib import Path

import torch

from kneeoa.data.cv_protocol import PORTABLE_SHA256, digest, fold_ids, load_protocol
from kneeoa.evaluation.classification import evaluate

from .model import CONFIGS, WEIGHTS, sha
from .study import OUTPUTS


def check_history(record, updates):
    history = record["history"]
    if len(history) != 20:
        raise ValueError("Expected 20 epochs")
    for i, log in enumerate(history, 1):
        expected = [0.01] if i == 1 else [0.001 if i == 2 else 0.0001] * 2
        if log["epoch"] != i or log["lr"] != expected or log["updates"] != updates:
            raise ValueError("Training schedule mismatch")
    if record["epoch"] != min(history, key=lambda log: log["val_loss"])["epoch"]:
        raise ValueError("Incorrect validation selection")


def verify_study(root, protocol):
    records = []
    for fold in range(1, 6):
        train, val, _ = fold_ids(protocol, fold)
        hashes = {}
        stats = None
        for name, backbone in CONFIGS.items():
            folder = root / name / "train" / f"fold{fold}"
            report = json.loads((folder / "training.json").read_text())
            check_history(report, len(train) // 32)
            identity = report["identity"]
            if stats is None:
                stats = identity["stats"]
            if identity != dict(
                config=name,
                train=digest(train),
                validation=digest(val),
                protocol_sha256=PORTABLE_SHA256,
                stats=stats,
                smoke=False,
                seed=42,
                imagenet=WEIGHTS[backbone],
            ):
                raise ValueError("Checkpoint training inputs differ")
            hashes[name] = sha(folder / "best.pt")
            if report["sha256"] != hashes[name]:
                raise ValueError("Checkpoint checksum mismatch")
            saved = torch.load(
                folder / "best.pt", map_location="meta", weights_only=True
            )
            if saved["identity"] != identity or saved["epoch"] != report["epoch"]:
                raise ValueError("Embedded checkpoint metadata mismatch")
        records.append(hashes)
    for name, members in OUTPUTS.items():
        expected = [[r[m] for m in members] for r in records]
        for dataset in ("oai", "most"):
            task = "kl" if name == "kl" else "kl_oarsi"
            result = evaluate(root / name / dataset, dataset, task, True)
            if result["checkpoints"] != expected:
                raise ValueError("Inconsistent inference checkpoint record")


if __name__ == "__main__":
    verify_study(Path(os.environ["JOB"]) / "runs" / "tiulpin2020", load_protocol())
    print("Verified 15 checkpoints and 40 prediction files")
