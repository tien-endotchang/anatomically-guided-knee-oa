"""Independent refits on licensed data. Paper verification has a separate entry point."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ORDER = (
    "prepare",
    "check",
    "p0",
    "ensemble",
    "grid",
    "loss",
    "most-ours",
    "most-t20",
    "prepare-cam",
    "hirescam",
    "anatomy",
    "quantus",
    "numbers",
    "tables",
    "matrices",
)
REQUIRED = {
    "images",
    "points",
    "most_labels",
    "scheme",
    "tiulpin",
    "most_cache",
    "hcgn",
    "antony",
    "dense",
    "drs",
}
H5 = dict(
    oai="V00_knee_patches_patient_grouped_16_100_all_feature.h5", most="MOST_M00_knee_patches_16_100.h5"
)


def settings(path, root):
    cfg = json.loads(path.read_text())
    raw = cfg.pop("raw", None)
    if set(cfg) != (REQUIRED if raw is not None else REQUIRED | set(H5)):
        raise ValueError("Use the example with raw inputs or replace raw with oai and most H5 paths")
    if raw is not None:
        if set(raw) != {"oai_labels", "most_images", "most_points"}:
            raise ValueError("Incomplete raw data paths")
        cfg.update(raw)
    result = {}
    for k, v in cfg.items():
        location = (path.parent / v).resolve()
        if root.is_relative_to(location) or location.is_relative_to(root):
            raise ValueError("Choose a private working directory separate from input trees")
        result[k] = location
    if raw:
        result.update({k: root / "data" / k / h for k, h in H5.items()})
    return result


def baseline_dirs(c):
    t, s = c["tiulpin"], c["scheme"] / "results"
    return {
        "hcgn/kl": c["hcgn"],
        "densenet_drs/antonycnn/kl": c["antony"],
        "dense_single": c["dense"],
        "densenet_drs/densenet121_drs/kl": c["drs"],
        "tiulpin2018/kl": s / "ensemble/tiulpin2018/kl",
        "t18_single": s / "single/tiulpin2018/kl",
        "tiulpin2020/kl": t / "kl",
        "tiulpin2020/kl_oarsi": t / "kl_oarsi",
        "joint_a": t / "joint_a",
        "joint_b": t / "joint_b",
    }


def configs(c, r):
    from kneeoa.refits import task_root

    p0 = r / "p0"
    models = baseline_dirs(c)
    models.update({"ours/" + k: task_root(p0, k) for k in ("kl", "kl_oarsi")})
    images = dict(
        dicom=c["images"],
        points=r / "cam-points",
        h5=c["oai"],
        splits=r / "splits",
        ours=p0,
        scheme=c["scheme"],
    )
    inputs = dict(
        oai=c["oai"],
        most=c["most"],
        models=models,
        refit=p0,
        ours_ensemble=r / "ensemble/results",
        grid41=r / "grid",
        loss=r / "loss",
        most_oarsi=dict(ours=r / "most-ours", tiulpin2020=r / "most-t20"),
        most_seeds=r / "most-ours",
        hirescam=r / "cam",
    )
    return {"inputs.json": inputs, "images.json": images}


def bind(dest, data):
    body = json.dumps(data, default=str, sort_keys=True, indent=2) + "\n"
    if dest.exists():
        if dest.read_text() != body:
            raise ValueError(f"Changed configuration at {dest.name}. Choose a fresh run.")
    else:
        with dest.open("x") as f:
            f.write(body)


def launch(module, *args):
    subprocess.run([sys.executable, "-B", "-m", "kneeoa." + module, *args], check=True)


def stage(step, c, r, device):
    ours = "methods.ours."
    if step == "prepare":
        if "oai_labels" in c:
            for name, images, points in (
                ("oai", "images", "points"),
                ("most", "most_images", "most_points"),
            ):
                launch(
                    ours + "preprocessing.prepare_" + name,
                    "--images",
                    c[images],
                    "--points",
                    c[points],
                    "--labels",
                    c[name + "_labels"],
                    "--out",
                    c[name].parent,
                )
        launch("data.generate_cv_folds", "--restore")
    elif step == "check":
        launch(ours + "p0_study", "check", "--out", r / "p0")
    elif step in ("p0", "ensemble", "grid"):
        module = {"p0": "p0_study", "ensemble": "p0_ensemble", "grid": "grid_study"}[step]
        extra = {
            "p0": [],
            "ensemble": ["--p0", r / "p0"],
            "grid": ["--images", c["images"], "--points", c["points"]],
        }[step]
        launch(ours + module, "all", "--out", r / step, *extra)
    elif step == "loss":
        launch(
            ours + "ablation_loss_weight",
            "--out",
            r / step,
            "--device",
            "cuda",
            "--h5",
            c["oai"],
            "--epochs",
            "200",
        )
    elif step in ("most-ours", "most-t20"):
        from kneeoa.refits import task_root

        args = (
            ["ours", "--root", task_root(r / "p0", "kl_oarsi"), "--extra-seeds", r / "ensemble"]
            if step == "most-ours"
            else ["tiulpin2020", "--root", c["tiulpin"], "--cache", c["most_cache"]]
        )
        launch(
            "evaluation.most_oarsi",
            *args,
            "--labels",
            c["most_labels"],
            "--h5",
            c["most"],
            "--out",
            r / step,
            "--device",
            device,
            "--refit",
            r / "p0",
        )
    elif step in ("prepare-cam", "hirescam", "anatomy", "quantus"):
        launch(
            "explainability",
            "prepare" if step == "prepare-cam" else step,
            "--config",
            r / "images.json",
            "--out",
            r / "cam",
            "--device",
            device,
            "--refit",
        )
    else:
        extra = ["--config", r / "inputs.json"] if step == "numbers" else ["--out", r / step]
        launch("publication", step, "--numbers", r / "numbers", *extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*ORDER, "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
        help="MOST and Quantus only. Training needs one CUDA device.",
    )
    args = parser.parse_args()
    root = args.out.resolve()
    c = settings(args.config.resolve(), root)
    os.umask(0o077)
    os.environ.update(
        KNEEOA_OAI_H5=str(c["oai"]),
        KNEEOA_MOST_H5=str(c["most"]),
        KNEEOA_SPLIT_DIR=str(root / "splits"),
        KNEEOA_RUNS=str(root / "runs"),
    )
    from kneeoa import preflight

    if root.exists() and any(root.iterdir()) and not (root / "job.json").is_file():
        parser.error("Use an empty directory or an existing job")
    if args.stage in ("all", "check"):
        preflight.require_sources(c, args.stage == "all" and "oai_labels" in c)
    root.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(root / "job.json", dict(paths=c, device=args.device))
        for filename, data in configs(c, root).items():
            bind(root / filename, data)
        for step in ORDER if args.stage == "all" else [args.stage]:
            print("Running", step, flush=True)
            if step == "check" or (
                args.stage != "all" and step in ("p0", "ensemble", "grid", "loss", "numbers")
            ):
                bind(
                    root / "inputs.checked.json",
                    preflight.inputs(c, baseline_dirs(c), args.stage in ("grid", "all")),
                )
            if step == "prepare-cam":
                preflight.split_points(c["points"], root / "cam-points")
            stage(step, c, root, args.device)


if __name__ == "__main__":
    main()
