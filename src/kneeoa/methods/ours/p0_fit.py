"""P0 fold training from 2a700c3. Preserve loader order and RNG across folds."""

import json
import random
from datetime import UTC, datetime
from time import monotonic

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from .data_augmentation import PatchTransform
from .dataset import KneeMILDataset, mil_collate_fn
from .inference_k_fold import load_fold, predict
from .losses import CrossEntropy_MultiTask
from .model import HEADS, build_model, set_eval_bn
from .myutils import calculate_mean_std, compute_metrics
from .p0 import read, sha
from .train import run_epoch
from .train_k_fold import for_log, save_best_model


def utc():
    return datetime.now(UTC).isoformat()


def dump(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=float, allow_nan=False))
    tmp.replace(path)


def rng_snapshot(cuda):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, keys.tolist(), pos, has_gauss, cached),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if cuda else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def counts(labels):
    return {h: np.bincount(y, minlength=HEADS[h]).tolist() for h, y in labels.items()}


def grade_metrics(data):
    y, p = data["true_kl"], data["pred_kl"]
    cm = confusion_matrix(y, p, labels=range(5))
    positive = y >= 2
    score = data["prob_kl"][:, 2:].sum(axis=1)
    return dict(
        kl_macro_f1=float(f1_score(y, p, labels=range(5), average="macro", zero_division=0)),
        kl_mae=float(np.abs(p - y).mean()),
        overgrading=float((p > y).mean()),
        undergrading=float((p < y).mean()),
        error_ge2=float((np.abs(p - y) >= 2).mean()),
        kl2_auc=float(roc_auc_score(positive, score)) if np.unique(positive).size == 2 else None,
        kl2_sensitivity=float((p[positive] >= 2).mean()) if positive.any() else None,
        kl2_specificity=float((p[~positive] < 2).mean()) if (~positive).any() else None,
        kl_confusion=cm.tolist(),
        predicted_counts=cm.sum(axis=0).tolist(),
    )


def train_fold(directory, protocol, plan, cfg, f, weights):
    started, start = utc(), monotonic()
    task, device = plan["task"], cfg.DEVICE
    train, val = (protocol["folds"][f - 1][k] for k in ("train", "val"))
    mean, std = calculate_mean_std(
        cfg.H5_FILE, train, directory / f"mean_std_train_patches_fold{f}.npy", 65535.0
    )
    augment = PatchTransform(mean, std, True)
    train_data = KneeMILDataset(cfg.H5_FILE, train, task, augment)
    val_data = KneeMILDataset(cfg.H5_FILE, val, task, PatchTransform(mean, std, False))
    dl = dict(batch_size=cfg.BATCH_SIZE, collate_fn=mil_collate_fn)
    train_loader = DataLoader(train_data, shuffle=True, **dl)
    val_loader = DataLoader(val_data, **dl)
    model = build_model(task).to(device)
    weights = {h: w.to(device) for h, w in weights.items()}
    criterion = (
        torch.nn.CrossEntropyLoss(weight=weights["kl"])
        if task == "kl"
        else CrossEntropy_MultiTask(weights)
    )
    applied = weights if task == "kl" else criterion.class_weights
    dump(directory / f"class_weights_fold{f}.json", {h: w.tolist() for h, w in applied.items()})
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=10, factor=0.5)
    objectives = plan["checkpoints"]
    best = dict.fromkeys(objectives, -np.inf)
    # A separate generator keeps the diagnostic loader from shifting training RNG.
    diagnostic = DataLoader(val_data, generator=torch.Generator().manual_seed(cfg.SEED), **dl)
    set_eval_bn(model, "per_knee")
    train_time = val_time = 0.0
    with (directory / f"history_fold{f}.jsonl").open("x") as log:
        for epoch in range(1, cfg.NUM_EPOCHS + 1):
            lr = opt.param_groups[0]["lr"]
            t = monotonic()
            tr, y, pred, _ = run_epoch(train_loader, model, criterion, opt, device, True, cfg, "Train")
            tm = compute_metrics(y, pred)
            train_time += monotonic() - t
            t = monotonic()
            va, vy, vp, _ = run_epoch(
                val_loader, model, criterion, None, device, False, cfg, "Validation"
            )
            vm = compute_metrics(vy, vp)
            set_eval_bn(model, "running")
            fixed, fy, fp, _ = run_epoch(
                diagnostic, model, criterion, None, device, False, cfg, "Running BN"
            )
            set_eval_bn(model, "per_knee")
            if fy != vy:
                raise ValueError("Mismatched validation labels")
            fm = compute_metrics(fy, fp)
            val_time += monotonic() - t
            scheduler.step(va["legacy"])
            row = dict(
                epoch=epoch,
                train=for_log(tm),
                val=for_log(vm),
                lr=lr,
                next_lr=opt.param_groups[0]["lr"],
                scheduler_value=va["legacy"],
                train_loss=tr["legacy"],
                val_loss=va["legacy"],
                train_weighted_loss=tr["weighted"],
                val_weighted_loss=va["weighted"],
                train_head_losses=tr["heads"],
                val_head_losses=va["heads"],
                sampled_counts=counts(y),
            )
            row.update(
                val_bn="per_knee",
                running_val=for_log(fm),
                running_val_loss=fixed["legacy"],
                running_val_weighted_loss=fixed["weighted"],
                running_val_head_losses=fixed["heads"],
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            for objective in objectives:
                best[objective] = save_best_model(
                    model,
                    task,
                    vm,
                    best[objective],
                    directory,
                    f - 1,
                    epoch,
                    cfg.protocol_sha256,
                    objective=objective,
                    eval_bn=plan.get("inference_bn"),
                )
            if epoch == 1 or epoch % 10 == 0:
                print(plan["run"], f"fold {f} epoch {epoch} best {best[cfg.selection]:.5f}", flush=True)
    if not all(np.isfinite(v) for v in best.values()):
        raise ValueError("No finite validation checkpoint")
    # Save before reloading the selected model, which consumes RNG on construction.
    state = rng_snapshot(device == "cuda")
    torch.save(state, directory / f"rng_fold{f}.pt")
    dump(
        directory / f"training_complete_fold{f}.json",
        dict(fold=f - 1, epochs=cfg.NUM_EPOCHS, protocol_sha256=cfg.protocol_sha256, eval_bn="per_knee"),
    )
    alternatives = {}
    for objective in objectives:
        ck = directory / f"best_model_{objective}_kappa_fold{f}.pth"
        info = read(directory / (ck.name + ".json"))
        selected, _ = load_fold(
            directory,
            protocol,
            f - 1,
            task,
            objective,
            device,
            allow_alternative=objective != cfg.selection,
        )
        arrays, scores = predict(selected, val_loader, device, cfg.missing)
        np.testing.assert_allclose(info["validation_qwk"], best[objective], atol=1e-9)
        for head in cfg.OARSI_TASKS:
            np.testing.assert_allclose(
                scores[head]["kappa"], info["validation_metrics"][head]["kappa"], atol=1e-6
            )
        suffix = "" if objective == cfg.selection else "_" + objective
        np.savez_compressed(directory / f"validation{suffix}_fold{f}.npz", **arrays)
        if objective == cfg.selection:
            checkpoint, best_info, data, metrics = ck, info, arrays, scores
        else:
            alternatives[objective] = dict(
                epoch=info["epoch"],
                score=best[objective],
                checkpoint_sha256=sha(ck),
                **grade_metrics(arrays),
            )
    restore_rng(state)
    kl = metrics["kl"]
    aux = {h: v["kappa"] for h, v in metrics.items() if h != "kl"}
    y, pred = data["true_kl"], data["pred_kl"]
    summary = dict(
        run=plan["run"],
        fold=f,
        best_epoch=best_info["epoch"],
        selection_qwk=best[cfg.selection],
        kl_qwk=kl["kappa"],
        kl_accuracy=kl["acc"],
        kl_weighted_f1=kl["f1"],
        oarsi_macro_qwk=float(np.mean(list(aux.values()))) if aux else None,
        started_utc=started,
        finished_utc=utc(),
        train_seconds=train_time,
        val_seconds=val_time,
        wall_seconds=monotonic() - start,
        checkpoint_sha256=sha(checkpoint),
        updates=cfg.NUM_EPOCHS * len(train_loader),
    )
    summary.update({h + "_qwk": aux.get(h) for h in HEADS if h != "kl"})
    summary.update(
        {
            f"kl_recall{i}": float(np.mean(pred[y == i] == i)) if (y == i).any() else None
            for i in range(5)
        }
    )
    summary.update(validation_bn="per_knee", **grade_metrics(data))
    for key in ("kl", "balanced"):
        summary[key + "_best_epoch"] = alternatives.get(key, {}).get("epoch")
    dump(directory / f"validation_alternatives_fold{f}.json", alternatives)
    dump(directory / f"summary_fold{f}.json", summary)
    return summary
