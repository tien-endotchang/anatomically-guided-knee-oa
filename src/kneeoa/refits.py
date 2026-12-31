"""Validation of newly trained runs. Never change the frozen paper inventories."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import isclose

from kneeoa.data.cv_protocol import digest, load_protocol
from kneeoa.methods.ours.p0 import PRIMARY, read, sha, verify_archive, verify_files

# Clean and perturbation engines run in a single process. Only the explicit
# --refit context may resolve the P0 study tree instead of a paper task root.
_active = ContextVar("refit_root", default=None)


@contextmanager
def attribution(root):
    token = _active.set(root)
    try:
        yield
    finally:
        _active.reset(token)


def active_root():
    return _active.get()


def plan_for(task):
    from kneeoa.methods.ours.p0_study import plans

    return next(p for p in plans() if p["task"] == task)


def task_root(root, task):
    return root / f"P0_{task}_s42" / "attempt_01" / "ours" / task


def load_selected(train, protocol, task, fold, device, selection, bn):
    from kneeoa.methods.ours.p0_study import selected_model

    root = active_root()
    if root is None or train != root / task / "train" or selection != PRIMARY[task] or bn != "per_knee":
        raise ValueError("Unexpected refit model path, selection or normalization")
    folder = task_root(root, task) / "train"
    return selected_model(folder, plan_for(task), protocol, fold, device)


def verified(root, task, dataset, *, grid=False):
    """Check the split, configuration, all exported weights, predictions and their pairing."""
    from kneeoa.methods.ours.p0_study import verify_training
    from kneeoa.methods.ours.train_k_fold import selection_score

    cv = load_protocol()
    plan = plan_for(task)
    folder = verify_training(root, plan, cv, placement="grid41_v1" if grid else None)
    cfg = read(folder / "config.json")
    expected = dict(
        BATCH_SIZE=16,
        LEARNING_RATE=1e-4,
        WEIGHT_DECAY=1e-4,
        bn_momentum=0.01,
        scheduler_loss="legacy",
        diagnostic_bn="running",
        smoke_dir=None,
    )
    if any(cfg[k] != v for k, v in expected.items()) or list(cfg["OARSI_TASKS"]) != plan["heads"]:
        raise ValueError("Unexpected training configuration")
    pred = folder.parent / dataset
    record = read(pred / "completed.json")
    key = record["inputs"]
    selection = PRIMARY[task]
    required = dict(
        dataset=dataset,
        task=task,
        protocol=digest(cv),
        labels=task if dataset == "oai" else "kl",
        train_sha256=sha(folder / "completed.json"),
    )
    if any(key.get(k) != v for k, v in required.items()) or set(record["files"]) != {
        "metrics.json",
        *(f"test_pred_fold{i}.npz" for i in range(1, 6)),
    }:
        raise ValueError("Refit predictions do not belong to this training export")
    verify_files(pred, record["files"])
    report = read(pred / "metrics.json")
    if not grid:
        from kneeoa.methods.ours import mil_inference

        mil_inference.verify(pred, folder, key)
    if (
        report["task"] != task
        or report["dataset"] != dataset
        or report["protocol_sha256"] != digest(cv)
        or report["selection"] != selection
        or report["training_config"]["inference_bn"] != "per_knee"
    ):
        raise ValueError("Mismatched refit prediction settings")
    for i, ck in zip(range(1, 6), report["checkpoints"], strict=True):
        name = f"best_model_{selection}_kappa_fold{i}.pth"
        meta = read(folder / (name + ".json"))
        done = read(folder / f"training_complete_fold{i}.json")
        if (
            ck["file"] != name
            or ck["epoch"] != meta["epoch"]
            or not isclose(ck["validation_qwk"], meta["validation_qwk"], rel_tol=0, abs_tol=1e-10)
            or meta["selection"] != selection
            or done["epochs"] != 200
            or any(
                m["fold"] != i - 1 or m["eval_bn"] != "per_knee" or m["protocol_sha256"] != digest(cv)
                for m in [meta, done]
            )
            or not isclose(
                selection_score(task, meta["validation_metrics"], selection),
                meta["validation_qwk"],
                rel_tol=0,
                abs_tol=1e-10,
            )
        ):
            raise ValueError(f"Refit checkpoint mismatch at fold {i}")
    return {"training": required["train_sha256"], "predictions": record["files"]}


def verify_model(config, task, dataset):
    path = config["models"]["ours/" + task]
    if "refit" not in config:
        return verify_archive(path, task, dataset)
    if path != task_root(config["refit"], task).resolve():
        raise ValueError("Unexpected primary refit directory")
    return verified(config["refit"], task, dataset)


def identity(root):
    return {task: sha(task_root(root, task) / "train/completed.json") for task in PRIMARY}


def mark(directory, root):
    marker = directory / "refit.json"
    if root is not None and not marker.exists():
        if any(directory.iterdir()):
            raise ValueError("Use an empty destination for refit attribution")
        import json

        with marker.open("x") as stream:
            json.dump(identity(root), stream)
    check_marker(directory, root)


def check_marker(directory, root):
    marker = directory / "refit.json"
    if marker.exists() != (root is not None) or (root is not None and read(marker) != identity(root)):
        raise ValueError("Attribution cache belongs to another mode or refit")


def clean_key(cfg, cv, private, input_key):
    """Bind new checkpoints separately. Preserve the paper DICOM reader and its fingerprint."""
    from importlib.metadata import version
    from pathlib import Path

    from kneeoa.explainability import workflow

    if active_root() != cfg["ours"]:
        raise ValueError("Missing active refit")
    ours = {task: verified(cfg["ours"], task, "oai") for task in PRIMARY}
    scheme = cfg["scheme"]
    report = read(scheme / "results/ensemble/tiulpin2018/kl/oai/metrics.json")
    checkpoints = []
    for f in workflow.FOLDS:
        root = scheme / f"fold{f}"
        meta = read(root / "outputs/summary.json")
        weights = {str(s): sha(root / f"seed{s}/best.pt") for s in (21, 42, 84)}
        if (
            meta["fold"] != f
            or weights != meta["checkpoints"]
            or report["checkpoints"][f - 1] != weights
        ):
            raise ValueError("Scheme C checkpoint mismatch")
        checkpoints.append((weights, meta["stats"]))
    return digest(
        dict(
            refit=ours,
            source=workflow.implementation("clean"),
            reader=sha(Path(__file__)),
            method=workflow.METHOD,
            protocol=digest(cv),
            scheme=checkpoints,
            input_key=input_key,
            inputs=workflow.verify_block(private / "inputs.npz", input_key),
            torch=version("torch"),
            inference="cpu",
        )
    )
