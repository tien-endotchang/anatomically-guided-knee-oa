#!/usr/bin/env python
"""OAI test and MOST inference for the DenseNet-DRS baselines, one dataset per run.

Counterpart of kneeoa.methods.ours.inference_k_fold. Adapted from
almikh/grading-knee-oa-using-densenets test.ipynb and test_ensemble.ipynb
(1e410c9) to the shared pipeline: the same 224 px ROI cache, the fixed OAI test
set from the shared protocol, the complete MOST cohort, the shared NPZ format and
the shared score/summarize.

Each run loads the five completed fold checkpoints and predicts the full cohort:
  --mode single    one trained model (e.g. densenet121 seed 42), softmax of its logits
  --mode ensemble  the original "DRS" ensemble: models of the same fold trained with
                   different random seeds; their logits are summed, then softmaxed

Outputs go to $KNEEOA_RUNS/densenet_drs/<key>/kl/<oai|most>/ unless --out is given:
  test_pred_fold1.npz ... test_pred_fold5.npz   ids, true_kl, prob_kl, pred_kl
  metrics.json                                  per-fold scores, mean and SD, checkpoints
  completed.json                                with --skip-complete: inputs and file hashes

As in Ours, an existing output directory is never overwritten. With
--skip-complete a run whose completed.json matches the same inputs and files is
skipped; anything else stops.

From the repository root:
    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.densenet_drs.inference_k_fold --dataset oai --model antonycnn --roi-root "$ROI_DIR"
    python -m kneeoa.methods.densenet_drs.inference_k_fold --dataset most --mode ensemble \
        --model densenet121 --seeds 42 21 84 --roi-root "$ROI_DIR"
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, fold_ids, load_protocol
from kneeoa.environment import record as record_environment
from kneeoa.evaluation.classification import score, summarize
from kneeoa.evaluation.predictions import read_fold
from kneeoa.methods.staging import staged_directory

from .dataset import test_dataset
from .debug import RUNS_DEBUG
from .train import MODELS, SEED, check_finite, file_hash, model_key, write_json

BATCH_SIZE = 64


def load_checkpoint(train_dir, model, fold, protocol, device, seed=SEED):
    """Strictly load one completed fold checkpoint and return it with its record."""
    path = train_dir / f"fold{fold}"
    done = json.loads((path / "complete.json").read_text())
    if file_hash(path / "best.pt") != done["sha256"]:
        raise ValueError(f"{path}/best.pt changed after training")
    saved = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
    if (saved["model"] != model or saved["fold"] != fold
            or saved["protocol_sha256"] != digest(protocol)):
        raise ValueError(f"{path}: checkpoint belongs to another model, fold or protocol")
    if saved["config"]["seed"] != seed:
        raise ValueError(f"{path}: unexpected checkpoint seed")
    train, val, _ = fold_ids(protocol, fold)
    if (saved.get("train_ids_sha256") != digest(list(train))
            or saved.get("val_ids_sha256") != digest(list(val))):
        raise ValueError(f"{path}: unexpected split IDs")
    # The checkpoint includes all parameters and buffers, including batch normalization.
    net = MODELS[model](for_training=False)
    net.load_state_dict(saved["state_dict"], strict=True)
    net.to(device=device, dtype=torch.float32).eval()
    record = dict(fold=fold, path=str(path / "best.pt"), sha256=done["sha256"],
                  seed=saved["config"]["seed"], epoch=saved["selection"]["epoch"],
                  validation=saved["selection"]["validation"])
    return net, record


@torch.inference_mode()
def predict(nets, loader, device):
    """Softmax of the summed logits (one net: its own softmax), with IDs from the same batch."""
    ids, labels, probs = [], [], []
    for x, y, keys in loader:
        x = x.to(device)
        logits = sum(net(x) for net in nets)
        check_finite(logits, "test outputs", "inference")
        probs.append(torch.softmax(logits, dim=1).cpu())
        labels.append(y)
        ids.extend(keys)
    p = torch.cat(probs).numpy().astype(np.float32)
    return dict(ids=np.asarray(ids, dtype=str), true_kl=torch.cat(labels).numpy().astype(np.int64),
                prob_kl=p, pred_kl=p.argmax(axis=1))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--dataset", choices=["oai", "most"], required=True)
    p.add_argument("--mode", choices=["single", "ensemble"], default="single")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--seed", type=int, default=SEED, help="single mode")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 21, 84], help="ensemble mode")
    p.add_argument("--roi-root", type=Path, required=True, help="folder with oai/ and most/ ROI caches")
    p.add_argument("--runs", type=Path, default=None, help="parent of the model keys (train dirs and default output)")
    p.add_argument("--out", type=Path, default=None, help="default: <runs>/<key>/kl/<dataset>")
    p.add_argument("--skip-complete", action="store_true", help="reuse verified inference results")
    p.add_argument("--debug", action="store_true",
                   help="local sample cache: default runs densenet_drs_debug, skips full-cohort checks")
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
    args.runs = args.runs or (RUNS_DEBUG if args.debug else RUNS / "densenet_drs")
    seeds = [args.seed] if args.mode == "single" else args.seeds
    if len(set(seeds)) != len(seeds) or (args.mode == "ensemble" and len(seeds) < 2):
        raise ValueError("An ensemble needs at least two distinct seeds")
    train_dirs = [args.runs / model_key(args.model, s) / "kl" / "train" for s in seeds]
    key = model_key(args.model, args.seed) if args.mode == "single" else f"{args.model}_drs"
    if (key == "densenet121_drs" and not args.debug and args.out is None
            and seeds != [42, 21, 84]):
        raise ValueError("Use seeds 42 21 84 for the study or set a separate --out")
    out = args.out or args.runs / key / "kl" / args.dataset
    folds = [1, 2, 3, 4, 5]
    cache = args.roi_root / args.dataset
    missing = {s: [f for f in folds if not (d / f"fold{f}" / "complete.json").is_file()]
               for s, d in zip(seeds, train_dirs)}
    missing = [f"seed {s} (folds {' '.join(map(str, fs))})" for s, fs in missing.items() if fs]
    if missing:   # a clear message, not a traceback
        sys.exit(f"Cannot test {key}: training is not complete for {', '.join(missing)}.\n"
                 f"Train those first (looked in {args.runs}).")
    protocol = load_protocol()

    if args.skip_complete:
        inputs = dict(dataset=args.dataset, task="kl", model=key, mode=args.mode, seeds=seeds,
                      protocol_sha256=digest(protocol), debug=args.debug,
                      roi=str(cache.resolve()), roi_summary_sha256=file_hash(cache / "summary.json"),
                      checkpoints={f"{d.parent.parent.name}/fold{f}": json.loads(
                          (d / f"fold{f}" / "complete.json").read_text())["sha256"]
                          for d in train_dirs for f in folds})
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
            loaded = [load_checkpoint(d, args.model, fold, protocol, device, s) for d, s in zip(train_dirs, seeds)]
            checkpoints.append(dict(fold=fold, members=[rec for _, rec in loaded]))
            path = work / f"test_pred_fold{fold}.npz"
            np.savez_compressed(path, **predict([net for net, _ in loaded], loader, device))
            del loaded
            if args.debug:  # a few local knees cannot pass the full-cohort format check
                saved = np.load(path)
                scores.append({"kl": {k: v if np.isfinite(v) else None   # QWK can be undefined on a few knees
                                      for k, v in score(saved["true_kl"], saved["pred_kl"]).items()}})
            else:  # score what was saved, through the shared format checks
                scores.append({"kl": score(*read_fold(path, args.dataset, "kl")["kl"])})
            print(args.dataset, "fold", fold, json.dumps(scores[-1]["kl"]), flush=True)
        report = dict(dataset=args.dataset, task="kl", model=key, mode=args.mode, seeds=seeds,
                      protocol_sha256=digest(protocol), folds=scores,
                      summary=None if args.debug else summarize(scores), checkpoints=checkpoints, debug=args.debug)
        write_json(work / "metrics.json", report)
        print(args.dataset, "summary", json.dumps(report["summary"] and report["summary"]["kl"]), flush=True)
        if args.skip_complete:
            write_json(work / "completed.json", dict(inputs=inputs, files=result_hashes(work, folds)))
            if not verified_complete(work, inputs, folds):
                raise RuntimeError(f"Missing completed predictions for {args.dataset}")


if __name__ == "__main__":
    main()
