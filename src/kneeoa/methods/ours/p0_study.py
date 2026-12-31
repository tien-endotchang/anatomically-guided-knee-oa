"""Reproduce only the two P0 tasks. The archived paper verifier stays in p0.py."""

import argparse
import csv
import fcntl
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from kneeoa.config import ROOT
from kneeoa.evaluation import most_joint
from kneeoa.data.cv_protocol import digest

from . import inference_k_fold as inference
from . import mil_inference as mil
from .config import DEFAULT_H5_FILE, MOST_H5_FILE, TASKS
from .dataset import KneeMILDataset, check_h5, mil_collate_fn
from .model import HEADS, build_model, set_eval_bn
from .myutils import compute_class_weights, create_transforms
from .p0 import read, sha
from .p0_fit import dump, train_fold, utc
from .resume import bind_training, check_prefix, finish_fold, fixed, require_training_gpu, restore_fold
from .train_k_fold import git_commit, result_hashes, selection_score

# Resolved P0 entries in the original 2C plan. Preserve even the metadata in the digest.
PLANS = {
    "kl": "6a7f22c99f844e54f95c4beb5248a2c463e2c7c21194ad1593b0bee1df10a462",
    "kl_oarsi": "9d5e0839dcd1187a39c28530c1986906f29cf710fbe656568ef2261ace3ade86",
}


def plans():
    rows = []
    for task in TASKS:
        plan = read(ROOT / "experiments/p0" / f"{task}.json")
        if digest(plan) != PLANS[task]:
            raise ValueError(f"P0 settings changed for {task}")
        rows.append(plan)
    return rows


def prepare(h5, protocol, settings, smoke=False):
    """Derive weights from each training partition and compare with the archived plan."""
    with h5py.File(h5) as hf:
        labels = {k: np.r_[hf[k]["kl_grade"][0], hf[k]["aux_feature"][0]] for k in protocol["pool_ids"]}
    jobs = []
    for plan in settings:
        folds = []
        for fold, expected in zip(protocol["folds"], plan["folds"], strict=True):
            a = np.stack([labels[k] for k in fold["train"]])
            if not np.isin(a[:, 0], range(5)).all() or not np.isin(a[:, 1:], [-999, 0, 1, 2, 3]).all():
                raise ValueError("Invalid training labels")
            if not smoke and (fold["fold"] + 1, len(a), len(fold["val"])) != (
                expected["fold"],
                expected["n_train"],
                expected["n_val"],
            ):
                raise ValueError("Fold mismatch")
            weights = {}
            for j, head in enumerate(plan["heads"]):
                y = a[:, j].astype(int)
                count = np.bincount(y[y != -999], minlength=HEADS[head])
                if not count.sum() or (not j and not count.min()):
                    raise ValueError(f"Insufficient training labels for {head}")
                weights[head] = compute_class_weights(count, "cpu")
                if not smoke:
                    np.testing.assert_array_equal(
                        count, expected["expected_grade_counts_per_epoch"][head]
                    )
                    np.testing.assert_allclose(
                        weights[head], expected["loss_class_weights"][head], atol=1e-6
                    )
            folds.append(weights)
        jobs.append((plan, folds))
    return jobs


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def publish(root, config, protocol, folders):
    """Expose a flat, inference-compatible training directory only after fold 5."""
    dest = root / "train"
    if dest.exists():
        if (
            read(dest / "config.json") != vars(config)
            or read(dest / "cv_folds.json") != protocol
            or read(dest / "completed.json") != result_hashes(dest, config.selection)
        ):
            raise ValueError(f"Invalid training export {dest}")
        return
    tmp = Path(mkdtemp(prefix=".export-", dir=root))
    dump(tmp / "config.json", vars(config))
    dump(tmp / "cv_folds.json", protocol)
    for directory in folders:
        for name in read(directory / "verified.json")["files"]:
            if not name.startswith(("rng_", "summary_", "validation_")):
                shutil.copyfile(directory / name, tmp / name)
    dump(tmp / "completed.json", result_hashes(tmp, config.selection))
    tmp.rename(dest)


def check_device_forward(device):
    """Preflight both model shapes on the actual backend before training."""
    with torch.no_grad():
        bags = list(torch.randn(16, 41, 1, 16, 16, device=device))
        for task in ("kl", "kl_oarsi"):
            model = build_model(task).to(device).eval()
            buffers = {k: v.clone() for k, v in model.named_buffers()}

            def forward(mode, inputs):
                out = set_eval_bn(model, mode)(inputs)[0]
                return out if task == "kl" else torch.cat(list(out.values()), 1)

            fixed = forward("running", bags)
            knee = forward("per_knee", bags)
            torch.testing.assert_close(knee[:1], forward("per_knee", bags[:1]), atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(fixed, forward("running", bags), atol=1e-5, rtol=1e-5)
            if not torch.isfinite(knee).all() or any(
                not torch.equal(v, buffers[k]) for k, v in model.named_buffers()
            ):
                raise RuntimeError(f"Invalid normalization output or modified BN buffers in {task}")
    print("Passed both model forward checks on", device, flush=True)


def execute(out, h5, protocol, jobs, revision, smoke=False, *, placement=None):
    device = "cpu" if smoke else "cuda"
    if not smoke:
        require_training_gpu()
        check_device_forward(device)
    total = 5 * len(jobs)
    stamp = dict(
        revision=revision,
        plans=[digest(p) for p, _ in jobs],
        h5_sha256=sha(h5),
        protocol=digest(protocol),
        smoke=smoke,
        torch=str(torch.__version__),
        device=device,
        cuda=torch.version.cuda,
        gpu=None if smoke else torch.cuda.get_device_name(),
    )
    if placement:
        if placement != "grid41_v1" or [plan for plan, _ in jobs] != plans():
            raise ValueError("Grid41 requires the two seed-42 plans")
        stamp["placement"] = placement
    stamp, gpu_uuid = bind_training(out, stamp)
    rows = []
    for plan, folds in jobs:
        task = plan["task"]
        tag = plan["run"]
        root = out / tag / "attempt_01" / "ours" / task
        root.mkdir(parents=True, exist_ok=True)
        fixed(root / "settings.json", plan)
        cfg = SimpleNamespace(
            task=task,
            smoke_dir=str(h5.parent) if smoke else None,
            missing=plan["missing"],
            H5_FILE=str(h5),
            CHECKPOINT_DIR=str(root / "train"),
            SEED=plan["seed"],
            DEFAULT_MAX_PIXEL_VALUE=65535.0,
            OARSI_TASKS={h: HEADS[h] for h in plan["heads"]},
            LEARNING_RATE=plan["optimizer"]["lr"],
            WEIGHT_DECAY=plan["optimizer"]["weight_decay"],
            BATCH_SIZE=plan["batch_size"],
            NUM_EPOCHS=2 if smoke else plan["epochs"],
            DEVICE=device,
            bn_momentum=plan["bn_momentum"],
            scheduler_loss="legacy",
            selection=plan["selection"],
            git_commit=revision,
            h5_mtime_ns=h5.stat().st_mtime_ns,
            protocol_sha256=digest(protocol),
            settings_sha256=digest(plan),
        )
        cfg.validation_bn = cfg.inference_bn = "per_knee"
        cfg.diagnostic_bn = "running"
        if placement:
            cfg.placement = placement
        cfg.checkpoints = plan["checkpoints"]
        fixed(root / "config.json", vars(cfg))
        random.seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        torch.manual_seed(cfg.SEED)
        folders = []
        check_prefix(root, len(folds), exported=(root / "train").exists())
        for f, weights in enumerate(folds, 1):
            folder = root / f"fold{f}"
            spec = digest([stamp, plan, vars(cfg), f])
            if folder.exists():
                restore_fold(folder, spec, f)
                print("Verified, skipping", tag, f, flush=True)
            else:
                tmp = Path(mkdtemp(prefix=f".partial-fold{f}-", dir=root))
                status = dict(run=tag, fold=f, started_utc=utc(), staging=str(tmp))
                dump(out / "status.json", dict(status, state="running"))
                print("Starting", tag, f, utc(), flush=True)
                train_fold(tmp, protocol, plan, cfg, f, weights)
                finish_fold(tmp, folder, spec, gpu_uuid)
            folders.append(folder)
            row = read(folder / f"summary_fold{f}.json")
            row.update(
                code_commit=revision,
                settings_sha256=cfg.settings_sha256,
                output=str(folder.relative_to(out)),
                gpu=stamp["gpu"],
            )
            rows.append(row)
            write_csv(out / "fold_results.csv", rows)
            dump(out / "status.json", dict(state="verified", run=tag, fold=f, verified_folds=len(rows)))
        publish(root, cfg, protocol, folders)
    if len(rows) != total:
        raise RuntimeError("Incomplete queue")
    dump(
        out / "status.json",
        dict(state="complete", verified_folds=total, finished_utc=utc(), smoke=smoke),
    )
    print(f"Verified {total} folds:", out, flush=True)


def directory(out, plan):
    return out / plan["run"] / "attempt_01/ours" / plan["task"] / "train"


def verify_training(out, plan, protocol, smoke=False, *, placement=None):
    """Check the complete export of this training job before its own evaluation."""
    folder = directory(out, plan)
    cfg = read(folder / "config.json")
    expected = dict(
        task=plan["task"],
        SEED=plan["seed"],
        selection=plan["selection"],
        settings_sha256=digest(plan),
        protocol_sha256=digest(protocol),
        NUM_EPOCHS=2 if smoke else 200,
        checkpoints=plan["checkpoints"],
        validation_bn="per_knee",
        inference_bn="per_knee",
        missing=plan["missing"],
    )
    if (
        cfg.get("placement") != placement
        or any(cfg.get(k) != v for k, v in expected.items())
        or read(folder.parent / "settings.json") != plan
        or read(folder / "cv_folds.json") != protocol
        or read(folder / "completed.json") != result_hashes(folder, plan["selection"])
    ):
        raise ValueError("Training export does not match the P0 job")
    return folder


def selected_model(folder, plan, protocol, fold, device):
    """Load the primary checkpoint of a verified refit. Paper inference still pins P0."""
    task, selection = plan["task"], plan["selection"]
    name = f"best_model_{selection}_kappa_fold{fold}.pth"
    meta = read(folder / (name + ".json"))
    done = read(folder / f"training_complete_fold{fold}.json")
    if (
        any(
            row["protocol_sha256"] != digest(protocol)
            or row["fold"] != fold - 1
            or row["eval_bn"] != "per_knee"
            for row in (meta, done)
        )
        or meta["selection"] != selection
        or meta["selection_metric"] != "kappa"
        or not np.isclose(
            selection_score(task, meta["validation_metrics"], selection), meta["validation_qwk"]
        )
    ):
        raise ValueError("Unexpected P0 checkpoint")
    model = build_model(task)
    model.load_state_dict(torch.load(folder / name, map_location="cpu", weights_only=True))
    set_eval_bn(model, "per_knee")
    _, transform = create_transforms(*np.load(folder / f"mean_std_train_patches_fold{fold}.npy"))
    return model.to(device).eval(), transform


def replay(folder, plan, protocol, dataset, path, ids, device, target, full):
    """Reload each selected checkpoint without replacing any grading output."""
    # The MOST joint pilot and full replay already cover all seven heads in most-ours.
    count = len(ids) if full else min(len(ids), 16)
    # Match the original batch boundaries. Missing OARSI labels do not remove a logit.
    keys = ids[:count]
    for fold in most_joint.FOLDS:
        model, transform = selected_model(folder, plan, protocol, fold, device)
        ds = KneeMILDataset(path, keys, "kl", transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, collate_fn=mil_collate_fn)
        rows, saved = mil.load(target, plan["task"], fold, ids)
        start = 0
        with torch.inference_mode():
            for bags, _, names, _ in loader:
                stop = start + len(bags)
                actual = model([bag.to(device) for bag in bags])[0]
                if torch.is_tensor(actual):
                    actual = {"kl": actual}
                if set(actual) != set(saved) or not np.array_equal(names, keys[start:stop]):
                    raise ValueError("Wrong MIL replay IDs or heads")
                for h, z in actual.items():
                    z = z.cpu()
                    expected = saved[h][start:stop]
                    error = (expected - z).abs().max().item()
                    prob = z.softmax(1).numpy()
                    diff = np.abs(rows["prob_" + h][start:stop] - prob).max()
                    changed = np.count_nonzero(rows["pred_" + h][start:stop] != prob.argmax(1))
                    if not (error <= mil.ATOL and diff <= mil.ATOL and changed == 0):
                        raise ValueError(f"MIL replay {dataset}/{plan['task']} {device} fold={fold} "
                                         f"head={h} logits={error} probability={diff} changed={changed}")
                start = stop
        if start != count:
            raise ValueError("Incomplete MIL replay")
    print(f"Verified {dataset}/{plan['task']} on {device}: {len(keys)} knees per fold", flush=True)


def evaluate(out, plan, protocol, dataset, path, ids, device, smoke=False, *, placement=None,
             verify_full=False, h5_hash=None):
    if placement and dataset != "oai":
        raise ValueError("Grid41 evaluates OAI only")
    folder = verify_training(out, plan, protocol, smoke, placement=placement)
    task = plan["task"]
    labels = task if dataset == "oai" else "kl"
    joint = dataset == "most" and task == "kl_oarsi"
    device = mil.resolve(device)
    target = folder.parent / dataset
    inputs = dict(
        dataset=dataset,
        task=task,
        labels=labels,
        models=str(folder.resolve()),
        protocol=digest(protocol),
        train_sha256=sha(folder / "completed.json"),
        h5=str(path.resolve()),
        h5_mtime_ns=path.stat().st_mtime_ns,
        **mil.runtime(device),
    )
    if not placement:
        inputs.update(mil_format=mil.FORMAT, h5_sha256=h5_hash or sha(path), ids=digest(list(ids)))
    if target.exists():
        if read(target / "completed.json") != dict(inputs=inputs, files=inference.result_hashes(target)):
            raise ValueError(f"Existing predictions differ at {target}. Check the device or use a fresh run.")
        if not placement:
            mil.verify(target, folder, inputs)
            if verify_full and not joint:
                replay(folder, plan, protocol, dataset, path, ids, device, target, True)
        return
    config = read(folder / "config.json")
    report = dict(
        **inputs,
        protocol_sha256=digest(protocol),
        folds=[],
        checkpoints=[],
        training_config={
            k: config[k] for k in ("git_commit", "bn_momentum", "scheduler_loss", "inference_bn")
        },
        training_missing=config["missing"],
        selection=plan["selection"],
    )
    with TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp) / dataset
        work.mkdir()
        exports = []
        for fold in range(1, 6):
            model, transform = selected_model(folder, plan, protocol, fold, device)
            ds = KneeMILDataset(path, ids, labels, transform)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=16, shuffle=False, collate_fn=mil_collate_fn
            )
            rows, scores, logits = mil.capture(
                model, loader, device, task, plan["missing"] if labels != "kl" else None
            )
            np.savez_compressed(work / f"test_pred_fold{fold}.npz", **rows)
            if joint:
                exports.append(most_joint.save(work, fold, rows, logits, most_joint.mil_source(folder, fold)))
            elif not placement:
                exports.append(mil.save(work, folder, task, fold, rows, logits))
            report["folds"].append(scores)
            name = f"best_model_{plan['selection']}_kappa_fold{fold}.pth"
            meta = read(folder / (name + ".json"))
            report["checkpoints"].append(
                dict(file=name, epoch=meta["epoch"], validation_qwk=meta["validation_qwk"])
            )
        report["summary"] = {}
        for head in scores:
            report["summary"][head] = {}
            for metric in ("acc", "f1", "kappa"):
                values = [r[head][metric] for r in report["folds"]]
                report["summary"][head][metric] = dict(mean=np.mean(values), std=np.std(values))
        if joint:
            report["joint_logits"] = most_joint.finish(
                work, "s42", digest(protocol), inputs["h5_sha256"], device, exports
            )
        elif not placement:
            report["mil_logits"] = exports
        dump(work / "metrics.json", report)
        if not placement:
            mil.verify(work, folder, inputs)
            if not joint:
                replay(folder, plan, protocol, dataset, path, ids, device, work, verify_full)
        dump(work / "completed.json", dict(inputs=inputs, files=inference.result_hashes(work)))
        work.rename(target)


def run(out, action, device="auto", verify_full=False):
    from kneeoa.data.generate_cv_folds import restore_protocol

    h5 = DEFAULT_H5_FILE
    restore_protocol(h5)
    protocol = check_h5(h5, "kl_oarsi")
    jobs = prepare(h5, protocol, plans())
    print("Verified P0 settings and five training partitions for both tasks")
    if action == "check":
        return
    if action != "train":
        device = mil.resolve(device)
        print("MIL grading device:", device, flush=True)
    if action in ("train", "all"):
        execute(out, h5, protocol, jobs, git_commit())
    for dataset, path in (("oai", h5), ("most", MOST_H5_FILE)):
        if action in ("test-" + dataset, "all"):
            ids = (
                protocol["test_ids"]
                if dataset == "oai"
                else inference.most_ids(path, check_patches=True)
            )
            if len(ids) != (1794 if dataset == "oai" else 5376):
                raise ValueError("Unexpected cohort size")
            h5_hash = sha(path)
            for plan, _ in jobs:
                evaluate(
                    out,
                    plan,
                    protocol,
                    dataset,
                    path,
                    ids,
                    device, verify_full=verify_full, h5_hash=h5_hash,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "test-oai", "test-most", "all"))
    parser.add_argument("--out", type=Path, required=True, help="Private P0 run directory")
    mil.add_device(parser)
    parser.add_argument("--verify-full", action="store_true",
                        help="Replay both OAI models and KL-only MOST. Joint MOST uses most-ours.")
    args = parser.parse_args()
    if args.verify_full and args.action in ("check", "train"):
        parser.error("--verify-full requires evaluation")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out.resolve(), args.action, args.mil_inference_device, args.verify_full)


if __name__ == "__main__":
    main()
