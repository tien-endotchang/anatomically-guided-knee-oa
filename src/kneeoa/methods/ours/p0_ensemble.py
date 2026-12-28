"""Additional P0 seeds and within-fold CPU logit sums from 05ee3dc."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.data.cv_protocol import digest
from kneeoa.data.generate_cv_folds import restore_protocol

from . import p0_study as study
from .config import DEFAULT_H5_FILE, MOST_H5_FILE, TASKS
from .dataset import KneeMILDataset, check_h5, mil_collate_fn
from .inference_k_fold import most_ids, predict
from .model import HEADS
from .myutils import compute_metrics
from .p0 import read, sha
from .p0_fit import dump
from .train_k_fold import git_commit

SEEDS = (21, 42, 84)
NAMES = ("seed21", "seed42", "seed84", "ensemble")


def plans():
    templates = {p["task"]: p for p in study.plans()}
    jobs = []
    for task in TASKS:
        for seed in (21, 84):
            tag = f"P0_{task}_s{seed}"
            jobs.append(
                dict(
                    templates[task],
                    run=tag,
                    seed=seed,
                    output=f"runs/ours_P0_ensemble/{tag}/attempt_01/ours/{task}/train",
                )
            )
    return jobs


def predict_member(model, loader, missing):
    """Keep unmodified model outputs while using the shared prediction and metric checks."""
    logits = {}

    def forward(bags):
        result = model(bags)
        outputs = result[0]
        for head, z in ({"kl": outputs} if torch.is_tensor(outputs) else outputs).items():
            logits.setdefault(head, []).append(z.cpu().numpy())
        return result

    rows, scores = predict(forward, loader, "cpu", missing)
    for head in scores:
        rows["logits_" + head] = np.concatenate(logits[head])
    return rows, scores


def combine(members, heads):
    if tuple(members) != SEEDS:
        raise ValueError("Expected seeds 21, 42, 84 in order")
    ids = members[42]["ids"]
    if len(set(ids)) != len(ids) or any(not np.array_equal(m["ids"], ids) for m in members.values()):
        raise ValueError("Missing, duplicate or misaligned IDs")
    rows, labels, preds = {"ids": ids}, {}, {}
    for h in heads:
        y = members[42]["true_" + h]
        logits = []
        for member in members.values():
            z = member["logits_" + h]
            if (
                not np.array_equal(member["true_" + h], y)
                or z.shape != (len(ids), HEADS[h])
                or not np.isfinite(z).all()
            ):
                raise ValueError(f"Inconsistent labels or logits for {h}")
            logits.append(torch.from_numpy(z))
        total = sum(logits)
        p = total.softmax(1).numpy()
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite ensemble probability")
        valid = y != -999
        rows["logits_" + h] = total.numpy()
        rows["true_" + h], rows["prob_" + h], rows["pred_" + h] = y, p, p.argmax(1)
        labels[h], preds[h] = y[valid], rows["pred_" + h][valid]
    metrics = compute_metrics(labels, preds)
    for h in heads:
        metrics[h]["n"] = len(labels[h])
    return rows, metrics


def evaluate(out, original, protocol, cohorts, *, fixture=False):
    jobs = {(p["task"], p["seed"]): p for p in [*study.plans(), *plans()]}
    models = {
        (task, seed): study.verify_training(original if seed == 42 else out, plan, protocol, fixture)
        for (task, seed), plan in jobs.items()
    }
    identity = dict(
        models={p["run"]: sha(models[key] / "completed.json") for key, p in jobs.items()},
        h5={d: sha(path) for d, (path, ids) in cohorts.items()},
        cohorts={d: digest(list(ids)) for d, (path, ids) in cohorts.items()},
    )
    target = out / "results"
    if target.exists():
        files = read(target / "complete.json")
        if (
            read(target / "inputs.json") != identity
            or files != inventory(target)
            or len(list(target.rglob("test_pred_fold*.npz"))) != 80
        ):
            raise ValueError("Changed ensemble inputs or outputs")
        return
    with TemporaryDirectory(dir=out) as tmp:
        results = Path(tmp) / "results"
        results.mkdir()
        dump(results / "inputs.json", identity)
        export(results, jobs, models, protocol, cohorts)
        dump(results / "complete.json", inventory(results))
        results.rename(target)


def inventory(root):
    return {
        str(p.relative_to(root)): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "complete.json"
    }


def export(results, jobs, folders, protocol, cohorts):
    summary, comparisons = [], []
    for task in TASKS:
        models = {s: folders[task, s] for s in SEEDS}
        for dataset, (h5, ids) in cohorts.items():
            labels = task if dataset == "oai" else "kl"
            heads = list(HEADS) if labels == "kl_oarsi" else ["kl"]
            scores = {name: [] for name in NAMES}
            # Reuse raw patches only. Each member still uses its own fold transform.
            ds = KneeMILDataset(h5, ids, labels, None)
            for fold in range(1, 6):
                members = {}
                for seed, folder in models.items():
                    norm = f"mean_std_train_patches_fold{fold}.npy"
                    np.testing.assert_array_equal(np.load(folder / norm), np.load(models[42] / norm))
                    target = (
                        results / f"seed{seed}" / "ours" / task / dataset / f"test_pred_fold{fold}.npz"
                    )
                    model, ds.transform = study.selected_model(
                        folder, jobs[task, seed], protocol, fold, "cpu"
                    )
                    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=mil_collate_fn)
                    members[seed], metrics = predict_member(
                        model, loader, "mask" if labels == "kl_oarsi" else None
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(target, **members[seed])
                    scores[f"seed{seed}"].append(metrics)
                rows, metrics = combine(members, heads)
                scores["ensemble"].append(metrics)
                dest = results / "ensemble" / "ours" / task / dataset
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / f"test_pred_fold{fold}.npz", **rows)
                print("Evaluated", task, dataset, fold, metrics["kl"], flush=True)
            for name, folds in scores.items():
                seeds = list(SEEDS) if name == "ensemble" else [int(name[4:])]
                info = dict(
                    dataset=dataset,
                    task=task,
                    seeds=seeds,
                    variant=name,
                    protocol_sha256=digest(protocol),
                    folds=folds,
                    summary={},
                    checkpoints={str(s): sha(models[s] / "completed.json") for s in seeds},
                )
                for head in heads:
                    row = dict(
                        task=task, dataset=dataset, head=head, variant=name, n=folds[0][head]["n"]
                    )
                    info["summary"][head] = {}
                    for key in ("acc", "f1", "kappa"):
                        values = np.array([f[head][key] for f in folds])
                        info["summary"][head][key] = dict(mean=values.mean(), std=values.std())
                        row[key + "_pct"], row[key + "_sd_pct"] = values.mean() * 100, values.std() * 100
                    summary.append(row)
                dump(results / name / "ours" / task / dataset / "metrics.json", info)
            for head in heads:
                for baseline in ("seed42", "mean_single"):
                    row = dict(task=task, dataset=dataset, head=head, baseline=baseline)
                    for key in ("acc", "f1", "kappa"):
                        v = np.array([[f[head][key] for f in scores[n]] for n in NAMES])
                        delta = 100 * (v[3] - (v[1] if baseline == "seed42" else v[:3].mean(0)))
                        row[key + "_points"], row[key + "_sd_points"] = delta.mean(), delta.std()
                    comparisons.append(row)
    study.write_csv(results / "summary.csv", summary)
    study.write_csv(results / "paired_deltas.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "evaluate", "all"))
    parser.add_argument("--p0", type=Path, required=True, help="Seed 42 run root")
    parser.add_argument("--out", type=Path, required=True, help="Separate root for seeds 21 and 84")
    args = parser.parse_args()
    out, original = args.out.resolve(), args.p0.resolve()
    if out.is_relative_to(original) or original.is_relative_to(out):
        parser.error("Use separate training trees")
    h5 = DEFAULT_H5_FILE
    restore_protocol(h5)
    protocol = check_h5(h5, "kl_oarsi")
    for plan in study.plans():
        study.verify_training(original, plan, protocol)
    jobs = study.prepare(h5, protocol, plans())
    print("Verified original seed-42 exports and four additional training plans")
    if args.action == "check":
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action in ("all", "train"):
            study.execute(out, h5, protocol, jobs, git_commit())
        if args.action in ("all", "evaluate"):
            most = most_ids(MOST_H5_FILE, check_patches=True)
            if len(most) != 5376:
                raise ValueError("Unexpected MOST cohort")
            evaluate(
                out,
                original,
                protocol,
                {"oai": (h5, protocol["test_ids"]), "most": (MOST_H5_FILE, most)},
            )


if __name__ == "__main__":
    main()
