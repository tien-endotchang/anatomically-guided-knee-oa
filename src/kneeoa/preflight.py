"""Check licensed inputs before launching a long independent run."""

from kneeoa.data.cv_protocol import PORTABLE_SHA256, load_protocol
from kneeoa.methods.ours.p0 import read, sha
from kneeoa.numerics.bundle import require


def baseline_evidence(dirs):
    from kneeoa.evaluation.predictions import read_fold
    from kneeoa.numerics.archives import MODELS, SEEDS

    require(len(set(dirs.values())) == len(dirs) == 10, "Duplicate or missing baseline roots")
    evidence = {}
    for dataset in ("oai", "most"):
        members = {}
        for model in MODELS:
            if model.key not in dirs:
                continue
            directory = dirs[model.key] / dataset
            meta = read(directory / "metrics.json")
            task = "kl_oarsi" if model.joint else "kl"
            require(
                meta["dataset"] == dataset
                and meta["task"] == task
                and len(meta["folds"]) == 5
                and meta["protocol_sha256"] == PORTABLE_SHA256,
                "Baseline task, fold or split mismatch",
            )
            if model.key.startswith("densenet") or model.key in (
                "dense_single",
                "tiulpin2018/kl",
                "t18_single",
            ):
                expected = SEEDS if len(model.parameters) == 3 else (42,)
                require(sorted(meta["seeds"]) == list(expected), "Wrong baseline seeds")
            members[model.key] = meta["checkpoints"]
            require(len(members[model.key]) == 5, "Missing fold checkpoints")
            hashes = [sha(directory / "metrics.json")]
            for f in range(1, 6):
                path = directory / f"test_pred_fold{f}.npz"
                read_fold(path, dataset, task)
                hashes.append(sha(path))
            evidence[model.key + "/" + dataset] = hashes
        require(
            members["tiulpin2020/kl_oarsi"]
            == [a + b for a, b in zip(members["joint_a"], members["joint_b"], strict=True)],
            "Unpaired T20 members",
        )
    return evidence


def oai_sources(c, *, full):
    """Check the full study's DICOM requirements before consulting the grid cache."""
    from kneeoa.data.oai_headers import check_headers
    from kneeoa.methods.ours.grid41 import inventory
    from kneeoa.methods.tiulpin2020.roi import bilateral

    protocol = load_protocol()
    keys = (k for k, _ in protocol["ordered_eligible"]) if full else protocol["test_ids"]
    people = {k[:-2] for k in keys}
    missing = sum(not (c["images"] / (p + ".dcm")).is_file() for p in people)
    cohort = "development and test" if full else "test"
    require(
        missing == 0,
        f"Missing OAI images for {missing} of {len(people)} {cohort} participants in {c['images']}",
    )
    if full:
        inventory(c["images"], c["points"], protocol)
        check_headers(c["images"], people, {key[:-2] for key in protocol["test_ids"]})
    for p in sorted(people):
        bilateral(c["points"] / p)


def inputs(c, dirs, full):
    from kneeoa.evaluation.cohorts import distribution
    from kneeoa.evaluation.most_oarsi import check_cache, cohort

    oai_sources(c, full=full)
    require(len(list(distribution(c["oai"], c["most"]))) == 21, "Incomplete cohort")
    ids, labels = cohort(c["most"], c["most_labels"])
    signature = check_cache(c["most_cache"], ids, labels, refit=True)
    from kneeoa.evaluation.most_export import verify_t20

    verify_t20(c["tiulpin"], signature)
    proof = baseline_evidence(dirs)
    for f in range(1, 6):
        scheme = c["scheme"] / f"fold{f}"
        meta = read(scheme / "outputs/summary.json")
        require(
            meta["fold"] == f
            and meta["checkpoints"] == {str(s): sha(scheme / f"seed{s}/best.pt") for s in (21, 42, 84)},
            "Wrong Scheme C weights",
        )
        for model in ("joint_a", "joint_b"):
            record = read(dirs[model] / "train" / f"fold{f}/training.json")
            require(
                record["sha256"] == read(dirs[model] / "most/metrics.json")["checkpoints"][f - 1][0],
                "Wrong MOST weights",
            )
    return dict(
        baselines=proof,
        cache=signature,
        h5=[sha(c[k]) for k in ("oai", "most")],
        labels=sha(c["most_labels"]),
        protocol=PORTABLE_SHA256,
    )


def split_points(src, dst):
    """Give the attribution reader one 74-point file per test knee, without editing source files."""
    from kneeoa.methods.tiulpin2020.roi import bilateral

    dst.mkdir(exist_ok=True)
    for pid in sorted({key[:-2] for key in load_protocol()["test_ids"]}):
        for side, points in bilateral(src / pid).items():
            path = dst / f"{pid}_{side}.pts"
            body = (
                "version: 1\nn_points: 74\n{\n"
                + "".join(f"{x:.17g} {y:.17g}\n" for x, y in points)
                + "}\n"
            )
            if path.exists():
                require(path.read_text() == body, "Changed test landmarks")
            else:
                with path.open("x") as file:
                    file.write(body)


def require_sources(c, raw):
    for key, path in c.items():
        if raw and key in ("oai", "most"):
            continue
        file = key in ("oai", "most") or key.endswith("_labels")
        if not (path.is_file() if file else path.is_dir()):
            raise FileNotFoundError("Check input " + key)
