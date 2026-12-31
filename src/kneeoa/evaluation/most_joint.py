"""Single-pass MOST member exports for new runs. The paper reader stays separate."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from kneeoa.data.cv_protocol import digest
from kneeoa.methods.ours.p0 import read, sha

from .cohorts import HEADS
from .most_oarsi import replay

FORMAT = "most-joint-v1"
SEEDS = ("s21", "s42", "s84")
BACKBONES = ("joint_a", "joint_b")
FOLDS = range(1, 6)


def mil_source(train, fold):
    return dict(
        checkpoint=sha(train / f"best_model_avg_kappa_fold{fold}.pth"),
        normalization=sha(train / f"mean_std_train_patches_fold{fold}.npy"),
    )


def t20_source(train):
    record = read(train / "training.json")
    if sha(train / "best.pt") != record["sha256"]:
        raise ValueError("Changed Tiulpin 2020 checkpoint")
    return dict(checkpoint=record["sha256"], normalization=digest(record["identity"]["stats"]))


def check_logits(ids, logits):
    if (
        ids.ndim != 1
        or ids.dtype.kind != "U"
        or not len(ids)
        or len(np.unique(ids)) != len(ids)
        or set(logits) != set(HEADS)
    ):
        raise ValueError("Expected unique MOST IDs and seven named heads")
    for h, z in logits.items():
        if (
            z.shape != (len(ids), 5 if h == "kl" else 4)
            or z.dtype != torch.float32
            or not torch.isfinite(z).all()
        ):
            raise ValueError(f"Invalid MOST logits for {h}")


def check_kl(ids, labels, z, ref):
    p = z.softmax(1).numpy()
    data = dict(ids=ids, true_kl=labels, pred_kl=p.argmax(1), prob_kl=p)
    if (
        ref["prob_kl"].shape != p.shape
        or not np.array_equal(ref["pred_kl"], ref["prob_kl"].argmax(1))
        or ("logits_kl" in ref and not np.array_equal(z.numpy(), ref["logits_kl"]))
    ):
        raise ValueError("Invalid saved KL reference")
    return replay(data, ref, slice(None))


def save(directory, fold, rows, logits, source):
    """Write alongside the legacy KL file, never into its fixed array schema."""
    ids = np.asarray(rows["ids"])
    check_logits(ids, logits)
    check_kl(ids, rows["true_kl"], logits["kl"], rows)
    dest = directory / "joint_logits"
    dest.mkdir(exist_ok=True)
    path = dest / f"fold{fold}.npz"
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / path.name
        np.savez_compressed(stage, ids=ids, **{h: z.numpy() for h, z in logits.items()})
        stage.replace(path)
    return dict(
        fold=fold, **source, logits=sha(path), reference=sha(directory / f"test_pred_fold{fold}.npz")
    )


def finish(directory, member, protocol, inputs, device, folds):
    if [r["fold"] for r in folds] != list(FOLDS):
        raise ValueError("Expected five joint exports")
    record = dict(
        format=FORMAT,
        member=member,
        protocol=protocol,
        inputs=inputs,
        batch=16 if member in SEEDS else 32,
        device=device,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        folds=folds,
    )
    path = directory / "joint_logits/manifest.json"
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(record, indent=2, allow_nan=False))
    stage.replace(path)
    return sha(path)


def verify(directory, member, protocol, inputs, sources):
    if member not in (*SEEDS, *BACKBONES):
        raise ValueError("Unknown MOST member")
    path = directory / "joint_logits/manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing single-pass MOST export for {member}. Run its initial evaluation.")
    meta = read(path)
    checksum = sha(path)
    if (
        read(directory / "metrics.json").get("joint_logits") != checksum
        or meta["format"] != FORMAT
        or meta["member"] != member
        or meta["protocol"] != protocol
        or meta["inputs"] != inputs
        or meta["batch"] != (16 if member in SEEDS else 32)
        or meta["device"] not in ("cpu", "cuda")
        or set(path.parent.glob("*.npz")) != {path.parent / f"fold{f}.npz" for f in FOLDS}
    ):
        raise ValueError(f"Wrong MOST export for {member}")
    for f, row, src in zip(FOLDS, meta["folds"], sources, strict=True):
        if row != dict(
            fold=f,
            **src,
            logits=sha(path.parent / f"fold{f}.npz"),
            reference=sha(directory / f"test_pred_fold{f}.npz"),
        ):
            raise ValueError(f"Changed MOST export for {member}, fold {f}")
    return meta


def load(directory, fold, ids, labels):
    with np.load(directory / f"joint_logits/fold{fold}.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids):
            raise ValueError("Wrong MOST knee order")
        logits = {h: torch.from_numpy(z[h]) for h in z.files if h != "ids"}
    check_logits(ids, logits)
    with np.load(directory / f"test_pred_fold{fold}.npz", allow_pickle=False) as ref:
        check_kl(ids, labels, logits["kl"], ref)
    return logits
