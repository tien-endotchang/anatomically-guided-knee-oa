"""Build MOST scoring files from first-pass logits and independently check checkpoints."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from kneeoa.data.cv_protocol import PORTABLE_SHA256, load_protocol
from kneeoa.methods.ours.p0 import read, sha
from kneeoa.numerics.bundle import paths, require

from . import most_joint as joint
from . import most_oarsi as original
from .cohorts import HEADS


def verify_t20(root, cache):
    from kneeoa.methods.tiulpin2020.verify import verify_checkpoints

    environment = read(root / "environment.json")
    require(
        environment.get("joint_format") == joint.FORMAT and environment["inputs"]["most"] == cache,
        "Run the current Tiulpin 2020 study with the matching MOST cache",
    )
    records = verify_checkpoints(root, load_protocol())
    expected = [[row[k] for k in joint.BACKBONES] for row in records]
    require(
        read(root / "kl_oarsi/most/metrics.json")["checkpoints"] == expected, "Unpaired Tiulpin members"
    )
    for member in joint.BACKBONES:
        sources = [joint.t20_source(root / member / "train" / f"fold{f}") for f in joint.FOLDS]
        directory = root / member / "most"
        meta = joint.verify(directory, member, PORTABLE_SHA256, cache, sources)
        require(
            meta["device"] == "cuda"
            and meta["gpu"] == environment["gpu"]
            and meta["torch"] == environment["torch"]
            and meta["cuda"] == environment["cuda"]
            and read(directory / "metrics.json")["checkpoints"] == [[s["checkpoint"]] for s in sources],
            "Changed Tiulpin device or checkpoints",
        )


def sources(config, model, h5_hash):
    """Bind the exact member files to the training artifacts and evaluation inputs."""
    models = config["models"]
    if model == "tiulpin2020":
        root = models["tiulpin2020/kl_oarsi"].parent
        require(all(models[k] == root / k for k in joint.BACKBONES), "Mixed Tiulpin roots")
        cache = read(config["most_cache"] / "summary.json")["manifest_sha256"]
        verify_t20(root, cache)
        return {k: root / k / "most" for k in joint.BACKBONES}

    from kneeoa import refits
    from kneeoa.methods.ours import mil_inference, p0_ensemble, p0_study

    root = config["ours_ensemble"]
    primary = refits.task_root(config["refit"], "kl_oarsi")
    require(models["ours/kl_oarsi"] == primary, "Unexpected seed-42 root")
    refits.verified(config["refit"], "kl_oarsi", "most")
    identity = read(root / "inputs.json")
    require(
        identity["seed42"]["kl_oarsi/most"] == sha(primary / "most/completed.json"),
        "Ensemble used different seed-42 predictions",
    )
    result = {"s42": primary / "most"}
    for plan in p0_ensemble.plans():
        if plan["task"] != "kl_oarsi":
            continue
        seed = plan["seed"]
        folder = p0_study.verify_training(root.parent, plan, load_protocol())
        directory = root / f"seed{seed}/ours/kl_oarsi/most"
        meta = joint.verify(
            directory,
            f"s{seed}",
            PORTABLE_SHA256,
            h5_hash,
            [joint.mil_source(folder, f) for f in joint.FOLDS],
        )
        require(mil_inference.matches_runtime(meta, identity["runtime"]),
                "Inconsistent MIL inference devices or software")
        result[f"s{seed}"] = directory
    primary_meta = read(result["s42"] / "joint_logits/manifest.json")
    require(mil_inference.matches_runtime(primary_meta, identity["runtime"]),
            "Changed primary MIL inference runtime")
    require(
        primary_meta["inputs"] == h5_hash,
        "Wrong seed-42 MOST HDF5",
    )
    return {k: result[k] for k in joint.SEEDS}


def checkpoint(config, member, fold, ids, labels, device):
    """Load a fresh model through the study loader. Never use stored logits as replay."""
    if member in joint.SEEDS:
        from kneeoa.methods.ours import p0_ensemble
        from kneeoa.refits import plan_for

        plan = (
            plan_for("kl_oarsi")
            if member == "s42"
            else next(
                p
                for p in p0_ensemble.plans()
                if p["task"] == "kl_oarsi" and p["seed"] == int(member[1:])
            )
        )
        root = config["refit"] if member == "s42" else config["ours_ensemble"].parent
        folder = root / plan["run"] / "attempt_01/ours/kl_oarsi"
        return original.ours(folder, config["most"], fold, device, plan=plan)

    from kneeoa.methods.tiulpin2020.experiment import infer
    from kneeoa.methods.tiulpin2020.model import predictions

    folder = config["models"][member] / "train" / f"fold{fold}"
    record = read(folder / "training.json")
    targets = {key: [grade] for key, grade in zip(ids, labels["kl"], strict=True)}

    def predict(keys, batch):
        z = infer(folder, record, config["most_cache"], keys, targets, device, 0, batch_size=batch)
        return predictions(z)

    return predict


def compare(expected, actual, name):
    require(set(expected) == set(actual) == set(HEADS), "Missing replay heads")
    largest = 0.0
    for h in HEADS:
        x, y = expected[h], actual[h]
        require(x.shape == y.shape and torch.isfinite(y).all(), f"Invalid {name} output for {h}")
        error = float((x - y).abs().max())
        changed = int((x.argmax(1) != y.argmax(1)).sum())
        require(
            error <= original.ATOL and not changed,
            f"{name}, head={h}, max_abs={error}, changed={changed}, atol={original.ATOL}",
        )
        largest = max(largest, error)
    return largest


def audit(predict, ids, idx, probabilities, batch, full):
    expected = {h: p[idx] for h, p in probabilities.items()}
    pilot = predict(ids[idx], 16)
    batch_max = compare(pilot, predict(ids[idx], 1), "batch 16 vs 1")
    check = dict(n=len(idx), batch_max=batch_max, pilot_max=compare(expected, pilot, "pilot vs saved"))
    if full:
        check["full_max"] = compare(probabilities, predict(ids, batch), "full replay")
    return check


def assemble(model, members, ids, labels, reference):
    """Rebuild all outputs without a model forward pass."""
    order = joint.SEEDS if model == "ours" else joint.BACKBONES
    require(set(members) == set(order), "Wrong MOST members")
    divisor = 1 if model == "ours" else 2
    z = {h: sum(members[k][h] for k in order) / divisor for h in HEADS}
    combined = joint.check_kl(ids, labels["kl"], z["kl"], reference)
    selected = members["s42"] if model == "ours" else z
    data = original.arrays(ids, labels, {h: t.softmax(1) for h, t in selected.items()})
    return data, combined


def run_fold(config, model, dirs, ids, labels, fold, dest, full):
    name = f"test_pred_fold{fold}.npz"
    idx = original.sample(ids, labels)
    members, checks, files = {}, {}, {}
    for k, directory in dirs.items():
        meta = read(directory / "joint_logits/manifest.json")
        device = meta["device"]
        try:
            z = joint.load(directory, fold, ids, labels["kl"])
            pred = checkpoint(config, k, fold, ids, labels, device)
            checks[k] = audit(
                pred, ids, idx, {h: t.softmax(1) for h, t in z.items()}, meta["batch"], full
            )
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f"MOST {k} fold={fold} device={device}: {exc}") from exc
        members[k] = z
        file = dest / f"{k}_{fold}.npz"
        shutil.copyfile(directory / f"joint_logits/fold{fold}.npz", file)
        files[file.name] = sha(file)
    base = config["models"][model + "/kl_oarsi"] / "most" / name
    combined = base
    if model == "ours":
        combined = config["ours_ensemble"] / "ensemble/ours/kl_oarsi/most" / name
        with np.load(config["ours_ensemble"] / "seed42/ours/kl_oarsi/most" / name) as ref:
            joint.check_kl(ids, labels["kl"], members["s42"]["kl"], ref)
    with np.load(combined, allow_pickle=False) as ref:
        data, result = assemble(model, members, ids, labels, ref)
    np.savez_compressed(dest / name, **data)
    return dict(
        fold=fold,
        members=files,
        checkpoint_checks=checks,
        ensemble_kl=result,
        ensemble_reference=sha(combined),
        reference=sha(base),
        prediction=sha(dest / name),
    )


def validate_run(config, model, record):
    """Reject paper replays, partial diagnostics and stale refit exports before scoring."""
    require(
        record.get("format") == joint.FORMAT
        and record["model"] == model
        and record["protocol"] == PORTABLE_SHA256
        and record["h5"] == sha(config["most"])
        and "mode" not in record
        and "paper_members" not in record
        and record["labels"] == sha(config["most_labels"])
        and record["atol"] == original.ATOL,
        "Expected a verified single-pass MOST export",
    )
    dirs = sources(config, model, record["h5"])
    require(record["sources"] == manifests(dirs), "MOST source manifests changed")
    if "refit" in config:
        require(record["pilot_size"] == 17, "Incomplete fixed MOST pilot")
    for f, row in zip(joint.FOLDS, record["folds"], strict=True):
        checks = row["checkpoint_checks"]
        result = row["ensemble_kl"]
        require(
            row["fold"] == f
            and set(checks) == set(dirs)
            and result["changed"] == 0
            and 0 <= result["max_abs"] <= original.ATOL,
            "Missing checkpoint checks or changed ensemble",
        )
        if model == "ours":
            file = config["ours_ensemble"] / f"ensemble/ours/kl_oarsi/most/test_pred_fold{f}.npz"
            require(sha(file) == row["ensemble_reference"], "Changed ensemble reference")
        for k in dirs:
            r = checks[k]
            fields = {"batch_max", "pilot_max"} | ({"full_max"} if record["full"] else set())
            require(
                r["n"] == record["pilot_size"] > 0
                and set(r) == fields | {"n"}
                and all(0 <= r[field] <= original.ATOL for field in fields)
                and row["members"][f"{k}_{f}.npz"] == sha(dirs[k] / f"joint_logits/fold{f}.npz"),
                "Unverified checkpoint, pilot or joint member",
            )


def manifests(dirs):
    return {k: sha(directory / "joint_logits/manifest.json") for k, directory in dirs.items()}


def export(config, model, full=False):
    dest = config["most_oarsi"][model]
    if dest.exists():
        raise FileExistsError(f"Use a fresh MOST destination: {dest}")
    ids, labels = original.cohort(config["most"], config["most_labels"])
    h5 = sha(config["most"])
    if model == "tiulpin2020":
        original.check_cache(config["most_cache"], ids, labels, refit=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    dirs = sources(config, model, h5)
    for directory in dirs.values():
        meta = read(directory / "joint_logits/manifest.json")
        if meta["device"] == "cuda":
            require(
                torch.cuda.is_available() and torch.cuda.device_count() == 1,
                "Select one visible CUDA GPU for the MOST checkpoint checks",
            )
            require(
                meta["gpu"] == torch.cuda.get_device_name()
                and meta["cuda"] == torch.version.cuda
                and meta["torch"] == str(torch.__version__),
                "Use the GPU model and PyTorch/CUDA build recorded in the initial MOST export",
            )
    record = dict(
        format=joint.FORMAT,
        model=model,
        h5=h5,
        labels=sha(config["most_labels"]),
        protocol=PORTABLE_SHA256,
        sources=manifests(dirs),
        full=full,
        atol=original.ATOL,
        pilot_size=len(original.sample(ids, labels)),
        folds=[],
    )
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        for f in joint.FOLDS:
            row = run_fold(config, model, dirs, ids, labels, f, stage, full)
            record["folds"].append(row)
            print(model, f, row["checkpoint_checks"], flush=True)
        validate_run(config, model, record)
        (stage / "run.json").write_text(json.dumps(record, allow_nan=False, indent=2))
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("ours", "tiulpin2020"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-full", action="store_true")
    args = parser.parse_args()
    try:
        export(paths(args.config), args.model, args.verify_full)
    except (RuntimeError, ValueError) as exc:
        # The temporary export is discarded. Leave a diagnostic outside the scoring directory.
        error = args.config.parent / f"most-{args.model}-failure.log"
        with error.open("a") as stream:
            print(exc, file=stream)
        raise


if __name__ == "__main__":
    main()
