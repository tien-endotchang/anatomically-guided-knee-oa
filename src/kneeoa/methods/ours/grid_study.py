"""Grid41 paired OAI placement control, training and test evaluation from 7bf239d."""

import argparse
import fcntl
from pathlib import Path

import numpy as np

from kneeoa.data.cv_protocol import digest
from kneeoa.data.generate_cv_folds import restore_protocol

from . import grid41, mil_inference
from . import p0_study as study
from .config import DEFAULT_H5_FILE
from .dataset import check_h5
from .p0 import read, sha
from .p0_fit import dump, utc
from .train_k_fold import git_commit


def evaluate(out, path, protocol, jobs, smoke_dir, device):
    rows = []
    for plan, _ in jobs:
        task = plan["task"]
        study.evaluate(
            out,
            plan,
            protocol,
            "oai",
            path,
            protocol["test_ids"],
            device,
            bool(smoke_dir),
            placement=grid41.KIND,
        )
        target = study.directory(out, plan).parent / "oai"
        report = read(target / "metrics.json")
        if report["training_config"]["inference_bn"] != "per_knee":
            raise ValueError("Incorrect inference BN")
        for head in plan["heads"]:
            counts = {fold[head]["n"] for fold in report["folds"]}
            expected = 1794 if head in ("kl", "jsnm", "jsnl") else 1134
            if len(counts) != 1 or (not smoke_dir and counts != {expected}):
                raise ValueError(f"Inconsistent OAI test denominator for {head}")
            row = dict(placement=grid41.KIND, task=task, head=head, n=counts.pop())
            for metric in ("acc", "f1", "kappa"):
                values = [fold[head][metric] for fold in report["folds"]]
                row[metric] = np.mean(values)
                row[metric + "_sd"] = np.std(values)
            rows.append(row)
    study.write_csv(out / "oai_summary.csv", rows)
    dump(
        out / "grid_complete.json",
        dict(
            folds=10,
            smoke=bool(smoke_dir),
            summary_sha256=sha(out / "oai_summary.csv"),
            finished_utc=utc(),
        ),
    )
    print("Grid41 verified 10 training folds and 10 OAI test predictions", flush=True)


def run(out, source, images, points, revision, *, check=False, smoke_dir=None, device="auto"):
    source_hash = sha(source)
    if smoke_dir is None:
        restore_protocol(source)
    protocol = check_h5(source, "kl_oarsi", smoke_dir=smoke_dir)
    identity = dict(
        placement=grid41.KIND,
        source_sha256=source_hash,
        protocol=digest(protocol),
        revision=revision,
        images=str(images.resolve()),
        points=str(points.resolve()),
    )
    path = grid41.cache(out, source, images, points, protocol, identity)
    checked = check_h5(path, "kl_oarsi", smoke_dir=smoke_dir, placement=grid41.KIND)
    if checked != protocol:
        raise ValueError("Unpaired grid and anatomical partitions")
    jobs = study.prepare(path, protocol, study.plans(), bool(smoke_dir))
    print("Verified 41-patch grid and anatomical replay on the same folds")
    if check:
        return
    device = mil_inference.resolve("cpu" if smoke_dir else device)
    print("Grid41 grading device:", device, flush=True)
    study.execute(out, path, protocol, jobs, revision, bool(smoke_dir), placement=grid41.KIND)
    evaluate(out, path, protocol, jobs, smoke_dir, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "all"))
    for k in ("images", "points", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    mil_inference.add_device(parser)
    args = parser.parse_args()
    if not args.images.is_dir() or not args.points.is_dir():
        parser.error("Supply full OAI radiographs and landmarks")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, DEFAULT_H5_FILE, args.images, args.points, git_commit(),
            check=args.action == "check", device=args.mil_inference_device)


if __name__ == "__main__":
    main()
