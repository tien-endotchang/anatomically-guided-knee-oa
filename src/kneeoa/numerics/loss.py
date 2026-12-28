"""Read the three independent refits for S2. Never substitute a primary P0 metric."""
import json
from statistics import mean

import numpy as np

from kneeoa.data.cv_protocol import PORTABLE_SHA256, load_protocol
from kneeoa.evaluation.cohorts import HEADS
from kneeoa.methods.ours.p0 import read, sha, inventory, verify_files
from .bundle import require

FIELDS = ("kl_acc", "kl_f1", "kl_qwk", "oarsi_qwk", "seven_qwk")


def average(metrics):
    require(set(metrics) == set(HEADS), "Missing validation head")
    require(all(np.isfinite(row["kappa"]) for row in metrics.values()), "Invalid validation score")
    return mean(row["kappa"] for row in metrics.values())


def selected(folder, i):
    meta = read(folder / f"best_model_avg_kappa_fold{i}.pth.json")
    history = [json.loads(line) for line in (folder / f"history_fold{i}.jsonl").read_text().splitlines()]
    require([v["epoch"] for v in history] == list(range(1, 201)), "Incomplete history")
    top = max(history, key=lambda v: average(v["val"]))
    x = meta["validation_metrics"]
    require(meta["fold"] == i-1 and meta["epoch"] == top["epoch"] and top["val"] == x
            and meta["selection"] == "avg" and meta["eval_bn"] == "per_knee"
            and meta["protocol_sha256"] == PORTABLE_SHA256
            and abs(meta["validation_qwk"] - average(x)) < 1e-12, "Wrong selected checkpoint")
    oarsi = {h: x[h]["kappa"] for h in sorted(x) if h != "kl"}
    return dict(fold=i, epoch=top["epoch"], kl_acc=100*x["kl"]["acc"], kl_f1=100*x["kl"]["f1"],
                kl_qwk=100*x["kl"]["kappa"], oarsi_qwk=100*mean(oarsi.values()),
                seven_qwk=100*average(x), **{h+"_qwk": 100*v for h, v in oarsi.items()})


def run(config, out):
    primary = config["models"]["ours/kl_oarsi"] / "train"
    if "refit" in config:
        from kneeoa.refits import verify_model
        verify_model(config, "kl_oarsi", "oai")
    else:
        verify_files(primary, inventory(primary, "kl_oarsi"))
    out.track("p0", primary / "completed.json")
    rows, summary = [], []
    common = None
    for weight in (0.2, 0.5, 1.0):
        folder = config["loss"] / f"weight_{weight}"
        files = read(out.track(f"weight_{weight}", folder / "completed.json"))
        require(all((folder / f).resolve().is_relative_to(folder.resolve()) for f in files),
                "Invalid training inventory")
        expected = {"config.json", "cv_folds.json"}
        for i in range(1, 6):
            expected.update({f"history_fold{i}.jsonl", f"best_model_avg_kappa_fold{i}.pth",
                             f"best_model_avg_kappa_fold{i}.pth.json"})
        require(expected.issubset(files), "Incomplete loss inventory")
        verify_files(folder, files)
        cfg = read(folder / "config.json")
        load_protocol(folder / "cv_folds.json")
        require(cfg["SEED"] == 42 and cfg["task"] == "kl_oarsi" and cfg["selection"] == "avg"
                and cfg["inference_bn"] == "per_knee" and cfg["oarsi_weight"] == weight
                and cfg["missing"] == "mask", "Unexpected loss protocol")
        settings = {k: v for k, v in cfg.items() if k not in ("oarsi_weight", "CHECKPOINT_DIR")}
        require(common is None or settings == common, "Unmatched training settings")
        common = settings
        run_rows = []
        for i in range(1, 6):
            for name in (f"mean_std_train_patches_fold{i}.npy", f"class_weights_fold{i}.json"):
                require(sha(folder / name) == sha(primary / name), "Normalization or weights drift")
            run_rows.append(dict(weight=weight, **selected(folder, i)))
        rows.extend(run_rows)
        summary.append(dict(weight=weight, **{
            k + suffix: fn([r[k] for r in run_rows]) for k in FIELDS
            for suffix, fn in (("_mean", np.mean), ("_sd", np.std))}))
    out.settings.update(training_commit=common["git_commit"], sd_ddof=0, seed=42, epochs=200)
    out.write("loss_validation", rows)
    out.write("loss_summary", summary)
