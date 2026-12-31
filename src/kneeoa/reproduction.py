"""Independent refits on licensed data. Paper verification has a separate entry point."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ORDER = (
    "prepare",
    "grid-check",
    "check",
    "most-t20",
    "p0",
    "ensemble",
    "most-ours",
    "grid",
    "loss",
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
        most_labels=c["most_labels"],
        most_cache=c["most_cache"],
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


def stage(step, c, r, device, *, verify_full=False, mil_device="auto"):
    grading = ["--mil-inference-device", mil_device] if step in ("grid", "p0", "ensemble") else []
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
    elif step in ("grid-check", "grid"):
        launch(
            ours + "grid_study",
            "check" if step == "grid-check" else "all",
            "--out", r / "grid",
            "--images", c["images"],
            "--points", c["points"],
            *grading,
        )
    elif step == "check":
        launch(ours + "p0_study", "check", "--out", r / "p0")
    elif step == "p0":
        launch(ours + "p0_study", "all", "--out", r / "p0", *grading,
               *(["--verify-full"] if verify_full else []))
    elif step == "ensemble":
        launch(ours + "p0_ensemble", "all", "--out", r / "ensemble", "--p0", r / "p0", *grading)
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
        launch(
            "evaluation.most_export",
            "ours" if step == "most-ours" else "tiulpin2020",
            "--config", r / "inputs.json",
            *(["--verify-full"] if verify_full else []),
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
    parser.add_argument(
        "stage", choices=(*ORDER, "all"),
        help="Run prepare then grid-check before training to verify OAI DICOM headers and patch extraction.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--quantus-device", "--device", dest="device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
        help="Quantus perturbations only. MOST checks use the original inference devices.",
    )
    parser.add_argument("--mil-inference-device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="P0, ensemble and Grid41 grading. Auto prefers CUDA.")
    parser.add_argument("--verify-full", action="store_true",
                        help="Full checkpoint checks for p0, most-ours, most-t20 or all.")
    args = parser.parse_args()
    if args.verify_full and args.stage not in ("p0", "most-ours", "most-t20", "all"):
        parser.error("--verify-full applies to p0, most-ours, most-t20 or all")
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
    if args.stage in ("all", "p0", "ensemble", "grid", "loss"):
        # Fail before creating outputs or binding CPU grading on a login node.
        from kneeoa.methods.ours.resume import require_training_gpu

        require_training_gpu()
    if args.stage == "grid-check" and not (root / "job.json").is_file():
        parser.error("Run prepare before grid-check with the same --config and --out")
    root.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(root / "job.json", dict(paths=c, device=args.device, most="single-pass-v1"))
        for filename, data in configs(c, root).items():
            bind(root / filename, data)
        for step in ORDER if args.stage == "all" else [args.stage]:
            print("Running", step, flush=True)
            if step == "grid-check":
                # No baseline outputs are needed to check the full OAI cohort.
                preflight.oai_sources(c, full=True)
            if step == "check" or (
                args.stage != "all" and step in ("p0", "ensemble", "grid", "loss", "numbers")
            ):
                bind(
                    root / "inputs.checked.json",
                    preflight.inputs(c, baseline_dirs(c), full=step in ("check", "grid")),
                )
            if step == "prepare-cam":
                preflight.split_points(c["points"], root / "cam-points")
            mil_device = args.mil_inference_device
            if step in ("p0", "ensemble", "grid"):
                from kneeoa.methods.ours import mil_inference

                mil_device = mil_inference.resolve(mil_device)
                bind(root / "mil-device.json", mil_inference.runtime(mil_device))
            stage(step, c, root, args.device, verify_full=args.verify_full, mil_device=mil_device)


if __name__ == "__main__":
    main()
