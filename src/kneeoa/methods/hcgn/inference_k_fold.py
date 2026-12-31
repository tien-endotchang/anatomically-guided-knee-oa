#!/usr/bin/env python
"""OAI test and MOST inference for the HCGN baseline, one dataset per run.

Counterpart of kneeoa.methods.ours.inference_k_fold and
kneeoa.methods.densenet_drs.inference_k_fold: the same 384 px ROI cache, the
fixed OAI test set from the shared protocol, the complete MOST cohort, the
shared NPZ format and the shared score/summarize.

Each run loads the five completed fold checkpoints and predicts the full cohort
with each one (softmax of its logits).

Outputs go to $KNEEOA_RUNS/hcgn/kl/<oai|most>/ unless --out is given:
  test_pred_fold1.npz ... test_pred_fold5.npz   ids, true_kl, prob_kl, pred_kl
  metrics.json                                  per-fold scores, mean and SD, checkpoints
  completed.json                                with --skip-complete: inputs and file hashes

As in Ours, an existing output directory is never overwritten. With
--skip-complete a run whose completed.json matches the same inputs and files is
skipped; anything else stops.

From the repository root:
    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.hcgn.inference_k_fold --dataset oai --roi-root "$ROI_DIR"
    python -m kneeoa.methods.hcgn.inference_k_fold --dataset most --roi-root "$ROI_DIR"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, load_protocol
from kneeoa.environment import record as record_environment
from kneeoa.evaluation.classification import score, summarize
from kneeoa.evaluation.predictions import read_fold
from kneeoa.methods.staging import staged_directory

from .dataset import test_dataset
from .debug import RUNS_DEBUG
from .train import build_model, check_finite, file_hash, write_json

BATCH_SIZE = 8


def load_checkpoint(train_dir, fold, protocol, device):
    """Strictly load one completed fold checkpoint and return it with its record."""
    path = train_dir / f"fold{fold}"
    done = json.loads((path / "complete.json").read_text())
    if file_hash(path / "best.pt") != done["sha256"]:
        raise ValueError(f"{path}/best.pt changed after training")
    saved = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
    if (saved["model"] != "hcgn" or saved["fold"] != fold
            or saved["protocol_sha256"] != digest(protocol)):
        raise ValueError(f"{path}: checkpoint belongs to another model, fold or protocol")
    net = build_model(pretrained=False)   # weights come only from the checkpoint
    net.load_state_dict(saved["state_dict"], strict=True)
    net.to(device=device, dtype=torch.float32).eval()
    record = dict(fold=fold, path=str(path / "best.pt"), sha256=done["sha256"],
                  seed=saved["config"]["seed"], epoch=saved["selection"]["epoch"],
                  validation=saved["selection"]["validation"])
    return net, record


@torch.inference_mode()
def predict(net, loader, device):
    """Softmax of the logits, with IDs from the same batch."""
    ids, labels, probs = [], [], []
    for x, y, keys in loader:
        logits = net(x.to(device))
        check_finite(logits, "test outputs", "inference")
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y)
        ids.extend(keys)
    p = torch.cat(probs).numpy().astype(np.float32)
    return dict(ids=np.asarray(ids, dtype=str), true_kl=torch.cat(labels).numpy().astype(np.int64),
                prob_kl=p, pred_kl=p.argmax(axis=1))


def finite(value):
    """Replace NaN and infinity by None, at any depth."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--dataset", choices=["oai", "most"], required=True)
    p.add_argument("--roi-root", type=Path, required=True, help="folder with oai/ and most/ ROI caches")
    p.add_argument("--runs", type=Path, default=None, help="parent of hcgn/ (train dir and default output)")
    p.add_argument("--out", type=Path, default=None, help="default: <runs>/hcgn/kl/<dataset>")
    p.add_argument("--skip-complete", action="store_true", help="reuse verified inference results")
    p.add_argument("--debug", action="store_true",
                   help="local --sample cache and hcgn_debug; skips full-cohort checks")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.debug and args.dataset != "oai":
        p.error("--debug covers OAI only")
    return args


def result_hashes(out, folds):
    files = ["metrics.json", *(f"test_pred_fold{f}.npz" for f in folds)]
    return {name: file_hash(out / name) for name in files}


def verified_complete(out, inputs, folds):
    """True if out holds a finished run for the same inputs; raises if out holds anything else."""
    if not out.exists():
        return False
    marker = out / "completed.json"
    try:
        if json.loads(marker.read_text()) == dict(inputs=inputs, files=result_hashes(out, folds)):
            return True
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    raise FileExistsError(f"Incomplete or different inference: {out}. Move it aside before retrying.")


def main():
    args = parse_args()
    device = torch.device(args.device)
    protocol = load_protocol()
    model_dir = (args.runs / "hcgn" if args.runs else
                 RUNS_DEBUG if args.debug else RUNS / "hcgn") / "kl"
    train_dir = model_dir / "train"
    out = args.out or model_dir / args.dataset
    folds = [1, 2, 3, 4, 5]
    cache = args.roi_root / args.dataset

    if args.skip_complete:
        inputs = dict(dataset=args.dataset, task="kl", model="hcgn",
                      protocol_sha256=digest(protocol), debug=args.debug,
                      roi=str(cache.resolve()), roi_summary_sha256=file_hash(cache / "summary.json"),
                      checkpoints={f"fold{f}": json.loads(
                          (train_dir / f"fold{f}" / "complete.json").read_text())["sha256"] for f in folds})
        if verified_complete(out, inputs, folds):
            print(f"Skipping verified complete inference: {out}")
            return
    with staged_directory(out) as work:
        work.mkdir()
        record_environment(str(device), sys.argv[1:])

        data = test_dataset(cache, args.dataset, protocol)
        loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.workers)
        scores, checkpoints = [], []
        for fold in folds:
            net, record = load_checkpoint(train_dir, fold, protocol, device)
            checkpoints.append(record)
            path = work / f"test_pred_fold{fold}.npz"
            np.savez_compressed(path, **predict(net, loader, device))
            del net
            if args.debug:  # a few local knees cannot pass the full-cohort format check
                saved = np.load(path)
                scores.append({"kl": score(saved["true_kl"], saved["pred_kl"])})
            else:  # score what was saved, through the shared format checks
                scores.append({"kl": score(*read_fold(path, args.dataset, "kl")["kl"])})
            print(args.dataset, "fold", fold, json.dumps(scores[-1]["kl"]), flush=True)
        report = dict(dataset=args.dataset, task="kl", model="hcgn", protocol_sha256=digest(protocol),
                      folds=scores, summary=summarize(scores), checkpoints=checkpoints, debug=args.debug)
        if args.debug:  # QWK can be undefined on a few knees; JSON has no NaN
            report = finite(report)
        write_json(work / "metrics.json", report)
        print(args.dataset, "summary", json.dumps(report["summary"] and report["summary"]["kl"]), flush=True)
        if args.skip_complete:
            write_json(work / "completed.json", dict(inputs=inputs, files=result_hashes(work, folds)))
            if not verified_complete(work, inputs, folds):
                raise RuntimeError(f"Missing completed predictions for {args.dataset}")


if __name__ == "__main__":
    main()
