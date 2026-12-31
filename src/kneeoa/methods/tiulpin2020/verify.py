"""Audit training, the 40 standard files and new joint exports when present."""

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


def verify_checkpoints(root, protocol):
    """Check training identity, fold statistics and checkpoint selection."""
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
    return records


def verify_study(root, protocol):
    from kneeoa.evaluation import most_joint

    environment = json.loads((root / "environment.json").read_text())
    records = verify_checkpoints(root, protocol)
    for name, members in OUTPUTS.items():
        expected = [[r[m] for m in members] for r in records]
        for dataset in ("oai", "most"):
            task = "kl" if name == "kl" else "kl_oarsi"
            result = evaluate(root / name / dataset, dataset, task, True)
            if dataset == "most" and name in most_joint.BACKBONES and "joint_format" in environment:
                if environment["joint_format"] != most_joint.FORMAT:
                    raise ValueError("Unexpected joint export format")
                most_joint.verify(
                    root / name / dataset, name, PORTABLE_SHA256, environment["inputs"]["most"],
                    [most_joint.t20_source(root / name / "train" / f"fold{f}") for f in most_joint.FOLDS],
                )
            if result["checkpoints"] != expected:
                raise ValueError("Inconsistent inference checkpoint record")

    if "joint_format" in environment:
        print("Verified 10 MOST joint-logit files")


if __name__ == "__main__":
    verify_study(Path(os.environ["JOB"]) / "runs" / "tiulpin2020", load_protocol())
    print("Verified 15 checkpoints and 40 prediction files")
