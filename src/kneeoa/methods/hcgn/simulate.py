#!/usr/bin/env python
"""Simulate a complete five-fold HCGN run on synthetic data, on CPU.

Shows what a finished run looks like (train/fold1-5, per-fold OAI test
predictions, metrics.json with mean and SD) without patient data or downloads.
Knees, labels, ROIs (random noise) and folds are all fake, and the model starts
from random weights, so the scores mean nothing. Never use the output for the study.

    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.hcgn.simulate                 # about 2-5 minutes
    python -m kneeoa.methods.hcgn.simulate --epochs 3 --out runs/sim_hcgn
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest
from kneeoa.evaluation.classification import score, summarize

from .dataset import test_dataset
from .inference_k_fold import load_checkpoint, predict
from .preprocessing import checksum
from .roi import FEMUR, PLATEAU, ROI_SIZE
from .train import ARCH, STUDY, write_json
from .train_k_fold import fit

FOLDS = [1, 2, 3, 4, 5]


def fake_protocol(pool_patients, test_patients):
    """Patients 9000000.. in the pool, split into 5 patient-grouped folds; the rest are test."""
    ids = [f"{9000000 + p}_{s}" for p in range(pool_patients + test_patients) for s in "LR"]
    labels = {k: i % 5 for i, k in enumerate(ids)}
    pool, test = ids[:2 * pool_patients], ids[2 * pool_patients:]
    folds = []
    for f in range(5):
        val = [k for k in pool if int(k[:7]) % 5 == f]
        folds.append(dict(fold=f, train=[k for k in pool if k not in val], val=val))
    return dict(ordered_eligible=[[k, labels[k]] for k in ids], pool_ids=pool, test_ids=test, folds=folds)


def write_cache(directory, labels, seed=0):
    """A ROI cache in the same layout as preprocessing.py, filled with noise."""
    (directory / "roi").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rows = {}
    for key, kl in labels.items():
        roi = rng.integers(0, 256, (ROI_SIZE, ROI_SIZE), dtype=np.uint8)
        cv2.imwrite(str(directory / "roi" / f"{key}.png"), roi)
        rows[key] = dict(kl=kl, plateau_indices=list(PLATEAU), femur_indices=list(FEMUR),
                         flipped=False, roi_size=ROI_SIZE, roi_sha256=checksum(roi))
    write_json(directory / "manifest.json", rows)
    write_json(directory / "summary.json", dict(dataset="oai", sample=False, synthetic=True,
                                                 knees=len(rows), manifest_sha256=digest(rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--out", type=Path, help="default: $KNEEOA_RUNS/sim_hcgn_<time>")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--pool-patients", type=int, default=10, help="2 knees each, 5 folds")
    p.add_argument("--test-patients", type=int, default=3)
    p.add_argument("--pretrained", action="store_true", help="download the ConvNeXt-T 22k weights")
    args = p.parse_args()

    job = args.out or RUNS / f"sim_hcgn_{time.strftime('%Y%m%d_%H%M%S')}"
    job.mkdir(parents=True, exist_ok=False)
    protocol = fake_protocol(args.pool_patients, args.test_patients)
    write_json(job / "fake_protocol.json", protocol)
    cache = job / "inputs" / "oai"
    write_cache(cache, dict(protocol["ordered_eligible"]))
    model_dir = job / "hcgn" / "kl"
    print(f"Output: {job}\n{len(protocol['pool_ids'])} development knees in 5 folds, "
          f"{len(protocol['test_ids'])} test knees, {args.epochs} epochs, CPU", flush=True)

    # Training: the real fit(), once per fold, as train_k_fold.py does.
    cfg = dict(STUDY, epochs=args.epochs, batch_size=args.batch_size)
    for fold in FOLDS:
        identity = dict(model="hcgn", arch=ARCH, fold=fold, config=cfg, roi=str(cache),
                        protocol_sha256=digest(protocol), synthetic=True)
        print(f"\n===== hcgn fold {fold}/5 =====", flush=True)
        fit(cache, protocol, fold, identity, model_dir / "train" / f"fold{fold}", 0, "cpu",
            pretrained=args.pretrained)

    # Inference: each fold's checkpoint on the same test set, as inference_k_fold.py does.
    out = model_dir / "oai"
    out.mkdir()
    loader = DataLoader(test_dataset(cache, "oai", protocol), batch_size=args.batch_size)
    scores, checkpoints = [], []
    for fold in FOLDS:
        net, record = load_checkpoint(model_dir / "train", fold, protocol, "cpu")
        rows = predict(net, loader, "cpu")
        np.savez_compressed(out / f"test_pred_fold{fold}.npz", **rows)
        scores.append({"kl": score(rows["true_kl"], rows["pred_kl"])})
        checkpoints.append(record)
        print("oai fold", fold, json.dumps(scores[-1]["kl"]), flush=True)
    report = dict(dataset="oai", task="kl", model="hcgn", protocol_sha256=digest(protocol),
                  folds=scores, summary=summarize(scores), checkpoints=checkpoints, synthetic=True)
    write_json(out / "metrics.json", report)

    print("\nOAI test (synthetic), mean +- SD over 5 folds:")
    for metric, value in report["summary"]["kl"].items():
        print(f"  {metric:5s} {value['mean']:.4f} +- {value['std']:.4f}")
    print(f"\nFiles under {job}:")
    for path in sorted(job.rglob("*")):
        if path.is_file() and "roi" not in path.parts:
            print("  ", path.relative_to(job))


if __name__ == "__main__":
    main()
