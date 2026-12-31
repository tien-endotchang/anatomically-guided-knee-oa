"""Validated, aligned prediction archives. Members are combined within each fit only."""
from math import prod
from typing import NamedTuple

import numpy as np

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha
from kneeoa.refits import verify_model
from .bundle import require

SEEDS = (21, 42, 84)
FEATURES = ("jsnl", "jsnm", "ostl", "osfl", "ostm", "osfm")
FOLDS = range(1, 6)


class Model(NamedTuple):
    key: str
    label: str
    title: str
    parameters: tuple
    shape: tuple
    joint: bool = False

    def specification(self):
        return dict(Panel="A   Single models" if len(self.parameters) == 1 else "B   Ensembles",
                    Model=self.label, Training="KL + OARSI" if self.joint else "KL only",
                    Members=len(self.parameters), Parameters=sum(self.parameters),
                    Shape="x".join(map(str, self.shape)), Input_KiB=prod(self.shape) / 256)


DENSE = (3, 224, 224)
PAIR = (2, 128, 128)
ROI = (3, 300, 300)
MIL = (41, 1, 16, 16)
MODELS = (
    Model("hcgn/kl", "HCGN", "HCGN", (32177573,), (3, 384, 384)),
    Model("densenet_drs/antonycnn/kl", "AntonyCNN", "AntonyCNN", (6658021,), DENSE),
    Model("dense_single", "DenseNet121", "DenseNet121", (6958981,), DENSE),
    Model("t18_single", "Tiulpin 2018", "Tiulpin 2018", (595077,), PAIR),
    Model("tiulpin2020/kl", "Tiulpin 2020", "Tiulpin 2020 KL", (26049269,), ROI),
    Model("ours/kl", "Ours", "Ours KL", (248262,), MIL),
    Model("joint_a", "Tiulpin 2020 A", "Tiulpin 2020 A", (26098445,), ROI, True),
    Model("joint_b", "Tiulpin 2020 B", "Tiulpin 2020 B", (25570317,), ROI, True),
    Model("ours/kl_oarsi", "Ours", "Ours Joint", (251358,), MIL, True),
    Model("densenet_drs/densenet121_drs/kl", "DenseNet121-DRS", "DenseNet121-DRS", (6958981,)*3, DENSE),
    Model("tiulpin2018/kl", "Tiulpin 2018", "Tiulpin 2018 x3", (595077,)*3, PAIR),
    Model("kl_ensemble", "Ours", "Ours KL x3", (248262,)*3, MIL),
    Model("tiulpin2020/kl_oarsi", "Tiulpin 2020", "Tiulpin 2020 A+B", (26098445, 25570317), ROI, True),
    Model("kl_oarsi_ensemble", "Ours", "Ours Joint x3", (251358,)*3, MIL, True),
)


def roots(config, out):
    paths = dict(config["models"])
    root = config["ours_ensemble"]
    inventory = read(out.track("ours_ensemble", root / "complete.json"))
    require(all(f"{which}/ours/{task}/{ds}/test_pred_fold{f}.npz" in inventory
                for which in ("ensemble", "seed21", "seed42", "seed84")
                for task in ("kl", "kl_oarsi") for ds in ("oai", "most") for f in FOLDS),
            "Incomplete MIL run inventory")
    for name, expected in inventory.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and sha(path) == expected, "Ensemble archive changed")
    if "refit" in config:
        from kneeoa.methods.ours import mil_inference
        from kneeoa.methods.ours.p0_ensemble import plans
        from kneeoa.methods.ours.p0_study import verify_training
        from kneeoa.data.cv_protocol import digest, load_protocol
        require("inputs.json" in inventory, "Missing input binding")
        identity = read(root / "inputs.json")
        require(set(identity.get("seed42", {})) == {f"{t}/{d}" for t in ("kl", "kl_oarsi")
                                                    for d in ("oai", "most")},
                "Expected all four seed-42 evaluations")
        require(identity["h5"] == {ds: sha(config[ds]) for ds in ("most", "oai")},
                "Ensemble evaluated on different H5 files")
        for plan in plans():
            folder = verify_training(root.parent, plan, load_protocol())
            require(identity["models"][plan["run"]] == sha(folder / "completed.json"),
                    "Different additional seed export")
    for task in ("kl", "kl_oarsi"):
        paths[task + "_ensemble"] = root / "ensemble/ours" / task
        for ds in ("oai", "most"):
            verify_model(config, task, ds)
            if "refit" in config:
                primary = paths["ours/" + task] / ds
                key = read(primary / "completed.json")["inputs"]
                require(identity["seed42"][f"{task}/{ds}"] == sha(primary / "completed.json")
                        and key["h5_sha256"] == identity["h5"][ds]
                        and key["ids"] == identity["cohorts"][ds]
                        and mil_inference.matches_runtime(key, identity["runtime"]),
                        "Different seed-42 predictions, inputs or device")
                for f in FOLDS:
                    with np.load(root / f"seed42/ours/{task}/{ds}/test_pred_fold{f}.npz",
                                 allow_pickle=False) as member:
                        require(digest(member["ids"].tolist()) == key["ids"], "Wrong MIL cohort order")
                        mil_inference.check_member(primary, member, task, f, member["ids"])
                marker = paths["ours/" + task] / "train/completed.json"
                require(identity["models"][f"P0_{task}_s42"] == sha(marker), "Different seed-42 export")
    require(len({paths[m.key] for m in MODELS}) == 14, "Duplicate model directories")
    for ds in ("oai", "most"):
        metadata = {}
        for model in MODELS:
            key = model.key
            meta = read(out.track(f"{key}/{ds}/metadata", paths[key] / ds / "metrics.json"))
            require(meta["dataset"] == ds and meta["protocol_sha256"] == PORTABLE_SHA256
                    and meta["task"] == ("kl_oarsi" if model.joint else "kl")
                    and len(meta["folds"]) == 5, f"Wrong archive identity for {key}")
            if "seeds" in meta:
                expected = SEEDS if len(model.parameters) == 3 else (42,)
                require(sorted(meta["seeds"]) == list(expected), "Unexpected ensemble seeds")
            metadata[key] = meta
        a, b, ab = [metadata[k]["checkpoints"] for k in ("joint_a", "joint_b", "tiulpin2020/kl_oarsi")]
        require(len(ab) == 5 and ab == [u+v for u, v in zip(a, b, strict=True)],
                "A and B checkpoints do not match the ensemble")
    return paths


def load(path, tag, out, ids=None):
    with np.load(out.track(tag, path), allow_pickle=False) as z:
        keys = z["ids"]
        require(keys.ndim == 1 and len(np.unique(keys)) == len(keys), "Duplicate or invalid IDs")
        order = keys.argsort()
        if ids is not None:
            require(np.array_equal(keys[order], ids), "Unpaired archive IDs")
        return {k: z[k][order] for k in z.files}


def prediction(archive, head, truth):
    y, p, z = [archive[key + "_" + head] for key in ("true", "pred", "prob")]
    n = 5 if head == "kl" else 4
    require(np.array_equal(y, truth) and p.dtype.kind in "iu", "Invalid or unpaired grades")
    require(z.shape == (len(y), n) and np.isfinite(z).all() and (z >= 0).all()
            and np.allclose(z.sum(1), 1, atol=1e-5) and np.array_equal(p, z.argmax(1)),
            "Inconsistent predictions")
    return p


def averaged_prediction(logits, n, classes):
    require(len(logits) == 2 and all(z.shape == (n, classes) and np.isfinite(z).all() for z in logits),
            "Invalid member logits")
    return (sum(logits) / len(logits)).argmax(1)


def check_mil(config, out, ds, task, fold, single, ensemble, heads):
    name = f"test_pred_fold{fold}.npz"
    members = [load(config["ours_ensemble"] / f"seed{s}/ours" / task / ds / name,
                    f"{ds}/{task}/{s}/{fold}", out, single["ids"]) for s in SEEDS]
    for h in heads:
        true = single["true_" + h]
        for m in members:
            prediction(m, h, true)
        require(np.array_equal(members[1]["pred_" + h], single["pred_" + h]), "Seed 42 drift")
        logits = sum(m["logits_" + h] for m in members)
        require(np.isfinite(logits).all() and np.array_equal(logits.argmax(1), ensemble["pred_" + h])
                and np.allclose(logits, ensemble["logits_" + h], atol=1e-5, rtol=1e-6),
                "MIL ensemble must sum logits within each fold")
