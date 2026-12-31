"""Run or audit scheme C. No test-time model selection."""

import argparse
import json
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch

from kneeoa.data.cv_protocol import PORTABLE_SHA256, digest, fold_ids
from kneeoa.data.generate_cv_folds import restore_protocol
from kneeoa.data.most_paths import most_sources
from kneeoa.evaluation import most_joint
from kneeoa.evaluation.classification import evaluate, score, summarize
from kneeoa.evaluation.cohorts import HEADS, read_cohorts, verify

from .dataset import statistics
from .experiment import arrays, infer, train
from .model import CONFIGS, WEIGHTS, sha
from .preprocessing import ensure_cache, write_json
from .sources import cohort

OUTPUTS = {k: [k] for k in CONFIGS}
OUTPUTS["kl_oarsi"] = ["joint_a", "joint_b"]


def verified_labels(oai, most):
    result = {"oai": {}, "most": {}}
    for split, rows in read_cohorts(oai, most):
        for head, grades in zip(HEADS, zip(*rows.values(), strict=True), strict=True):
            verify(split, head, rows, grades)
        dest = result["most" if split == "most" else "oai"]
        for key, row in rows.items():
            values = list(map(int, row))
            if split != "most" and any(v not in (-999, 0, 1, 2, 3) for v in values[1:]):
                raise ValueError("Unexpected OAI auxiliary grade")
            dest[key] = values if split != "most" else values[:1]
    return result


def publish(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        if path.suffix == ".npz":
            np.savez_compressed(stage, **value)
        else:
            write_json(stage, value)
        stage.replace(path)


def output_scores(data):
    result = {}
    for h in HEADS:
        if "true_" + h in data:
            y = data["true_" + h]
            ok = y != -999
            result[h] = score(y[ok], data["pred_" + h][ok])
    return result


def run_fold(
    root, inputs, labels, protocol, fold, weights, device, workers, smoke=False
):
    tr, va, te = fold_ids(protocol, fold)
    source = inputs / "oai"
    if smoke:
        present = json.loads((source / "manifest.json").read_text())
        tr = [k for k in tr if k in present][:2]
        va = [k for k in va if k in present][:4]
        if len(tr) < 2 or not va:
            raise ValueError("Insufficient smoke train or validation knees")
    stats = statistics(source, tr, labels["oai"])
    folders = {c: root / c / "train" / f"fold{fold}" for c in CONFIGS}
    trained = {
        c: train(
            folders[c],
            c,
            weights,
            source,
            labels["oai"],
            tr,
            va,
            stats,
            device,
            workers,
            smoke,
        )
        for c in CONFIGS
    }
    scores, exports = {}, {}
    cohorts = {"oai": va} if smoke else {"oai": te, "most": tuple(labels["most"])}
    for dataset, keys in cohorts.items():
        z = {
            c: infer(
                folders[c],
                trained[c],
                inputs / dataset,
                keys,
                labels[dataset],
                device,
                workers,
            )
            for c in CONFIGS
        }
        for name, members in OUTPUTS.items():
            data = arrays(keys, labels[dataset], dataset, *(z[m] for m in members))
            if smoke:
                continue
            publish(root / name / dataset / f"test_pred_fold{fold}.npz", data)
            scores.setdefault(name, {})[dataset] = output_scores(data)
            if dataset == "most" and name in most_joint.BACKBONES:
                exports[name] = most_joint.save(
                    root / name / dataset, fold, data, z[name], most_joint.t20_source(folders[name])
                )
    return dict(
        joint_exports=exports,
        models={
            k: {f: r[f] for f in ("epoch", "sha256", "parameters", "history")}
            for k, r in trained.items()
        },
        scores=scores,
        stats=stats,
    )


def finish(root, records, cache, device):
    results = {}
    for name, members in OUTPUTS.items():
        task = "kl" if name == "kl" else "kl_oarsi"
        checkpoints = [[r["models"][m]["sha256"] for m in members] for r in records]
        results[name] = {}
        for dataset in ("oai", "most"):
            directory = root / name / dataset
            folds = [r["scores"][name][dataset] for r in records]
            extra = {}
            if dataset == "most" and name in most_joint.BACKBONES:
                extra["joint_logits"] = most_joint.finish(
                    directory, name, PORTABLE_SHA256, cache, device,
                    [r["joint_exports"][name] for r in records],
                )
            publish(
                directory / "metrics.json",
                dict(
                    dataset=dataset,
                    task=task,
                    protocol_sha256=PORTABLE_SHA256,
                    folds=folds,
                    summary=summarize(folds),
                    checkpoints=checkpoints,
                    **extra,
                ),
            )
            results[name][dataset] = evaluate(directory, dataset, task, True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["local", "prepare", "gpu", "study", "all"])
    args = parser.parse_args()
    local = args.stage == "local"
    job = Path(os.environ["JOB"])
    if local:
        job = job / "sample"
    inputs = job / "inputs"
    weights = Path(os.environ["WEIGHTS"])
    oai = Path(os.environ["KNEEOA_OAI_H5"])
    most = Path(os.environ["KNEEOA_MOST_H5"])
    protocol = restore_protocol(oai)
    labels = verified_labels(oai, most)
    device = "cpu" if local else "cuda"
    workers = 0 if local else int(os.getenv("WORKERS", "2"))
    if args.stage != "prepare" and not local and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for formal study")
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    info = dict(
        joint_format=most_joint.FORMAT,
        revision=os.environ["KNEEOA_REVISION"],
        protocol_sha256=digest(protocol),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        cv2=cv2.__version__,
        numpy=np.__version__,
        weights=WEIGHTS,
        versions={
            pkg: version(pkg)
            for pkg in (
                "solt",
                "pretrainedmodels",
                "safetensors",
                "pydicom",
                "h5py",
                "scikit-learn",
            )
        },
        workers=workers,
    )
    base = (
        Path(os.getenv("OAI_ROOT", "/data/net/datasets/OAI_Extracted/images/xray"))
        / "V00"
    )
    if not local:
        most_dirs = most_sources(inputs / "most", default_root="/data/net/datasets/MOST")
    caches = {}
    for dataset in ["oai"] if local else ["oai", "most"]:
        images, points = (
            (
                Path(os.getenv("OAI_IMAGES", base)),
                Path(os.getenv("OAI_POINTS", base / "bonefinder_pts")),
            )
            if dataset == "oai"
            else most_dirs
        )
        cache = ensure_cache(
            inputs / dataset,
            dataset,
            images,
            points,
            *cohort(dataset, most),
            sample=local,
            allow_build=args.stage in ("prepare", "local", "all")
            and not (job / "runs").exists(),
        )
        caches[dataset] = cache["manifest_sha256"]
        publish(job / f"{dataset}_summary.json", dict(**info, cache=cache))
    if args.stage == "prepare":
        return
    for name, expected in WEIGHTS.items():
        if sha(weights / (name + ".safetensors")) != expected:
            raise ValueError(f"Invalid {name} ImageNet file")
    info["inputs"] = caches
    smoke_file = job / ("local_summary.json" if local else "gpu_summary.json")
    if args.stage in ("gpu", "all", "local"):
        with tempfile.TemporaryDirectory(dir=job) as tmp:
            check = run_fold(
                Path(tmp), inputs, labels, protocol, 3, weights, device, workers, True
            )
        publish(smoke_file, dict(environment=info, smoke=check))
    if args.stage in ("local", "gpu"):
        return
    if json.loads(smoke_file.read_text())["environment"] != info:
        raise ValueError("Run matching GPU preflight first")
    root = job / "runs" / "tiulpin2020"
    identity = root / "environment.json"
    if root.exists():
        if json.loads(identity.read_text()) != info:
            raise ValueError("Environment or inputs changed. Use a fresh JOB")
    else:
        publish(identity, info)
    records = [
        run_fold(root, inputs, labels, protocol, i, weights, device, workers)
        for i in range(1, 6)
    ]
    publish(
        job / "study_summary.json",
        dict(environment=info, training=records, results=finish(root, records, caches["most"], device)),
    )


if __name__ == "__main__":
    main()
