"""Joint grading on observed grades. MOST KL archives are not six-head predictions."""
import numpy as np

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha
from kneeoa.evaluation.cohorts import HEADS, read_cohorts, verify
from .archives import MODELS, FOLDS, SEEDS, FEATURES, load, roots, prediction, check_mil, averaged_prediction
from .bundle import require
from .kl import scores

JOINT = tuple(m for m in MODELS if m.joint)


def labels(config):
    for ds, rows in read_cohorts(config["oai"], config["most"]):
        if ds == "oai_dev":
            continue
        ids = np.array(sorted(rows))
        truth = {}
        for h in FEATURES:
            y = np.array([rows[k][HEADS.index(h)] for k in ids])
            verify(ds, h, ids, y)
            truth[h] = np.where(np.isin(y, [8, 9]), -999, y)
            require(np.isin(truth[h], [-999, 0, 1, 2, 3]).all(), "Unmapped feature grade")
        yield ds, ids, truth


def oai(paths, config, out, ids, truth, fold):
    data = {m.key: load(paths[m.key] / "oai" / f"test_pred_fold{fold}.npz",
                        f"oai/{m.key}/{fold}", out, ids) for m in JOINT}
    check_mil(config, out, "oai", "kl_oarsi", fold, data["ours/kl_oarsi"],
              data["kl_oarsi_ensemble"], FEATURES)
    return {(h, k): prediction(z, h, y) for h, y in truth.items() for k, z in data.items()}


def most(config, out, ids, truth, fold):
    def member(key, path):
        return load(path, f"most/{key}/{fold}", out, ids)

    dirs = config["most_oarsi"]
    name = f"test_pred_fold{fold}.npz"
    ti = member("t20", dirs["tiulpin2020"] / name)
    mil = member("ours", dirs["ours"] / name)
    backbones = {k: member(k, dirs["tiulpin2020"] / f"{k}_{fold}.npz")
                 for k in ("joint_a", "joint_b")}
    seeds = [member(s, config["most_seeds"] / f"s{s}_{fold}.npz") for s in SEEDS]
    result = {}
    for h, y in truth.items():
        t, p = prediction(ti, h, y), prediction(mil, h, y)
        both = averaged_prediction([z[h] for z in backbones.values()], len(y), 4)
        require(np.array_equal(both, t), "MOST A+B mismatch")
        require(np.array_equal(seeds[1][h].argmax(1), p), "MOST P0 mismatch")
        result[h, "tiulpin2020/kl_oarsi"] = t
        result[h, "ours/kl_oarsi"] = p
        for k, z in backbones.items():
            result[h, k] = z[h].argmax(1)
        values = [s[h] for s in seeds]
        require(all(z.shape == (len(y), 4) and np.isfinite(z).all() for z in values),
                "Invalid MOST MIL logits")
        result[h, "kl_oarsi_ensemble"] = sum(values).argmax(1)
    return result


def summarize(dataset, truth, fits):
    rows, confusion = [], []
    for h, y in truth.items():
        keep = y != -999
        for m in JOINT:
            counts = [np.bincount(4*y[keep] + f[h, m.key][keep], minlength=16).reshape(4, 4)
                      for f in fits]
            statistics = [scores(c) for c in counts]
            n = len(m.parameters)
            row = dict(dataset=dataset, head=h, panel="Single" if n == 1 else "Ensemble",
                       model=m.label, members=n, n=keep.sum())
            for label, key in (("acc", "accuracy"), ("weighted_f1", "f1"), ("qwk", "qwk")):
                values = [r[key] for r in statistics]
                row[label], row[label + "_sd"] = np.mean(values), np.std(values)
            rows.append(row)
            if dataset == "oai" and m.key == "ours/kl_oarsi":
                for i, cells in enumerate(sum(counts)):
                    for j, count in enumerate(cells):
                        confusion.append(dict(panel=h.upper(), true=i, predicted=j,
                                              pooled_count=count, fraction=count / cells.sum()))
    return rows, confusion


def check_members(directory, model, fold, record, *, required=False):
    # Older locked archives predate member digests. Refits must provide all of them.
    if "members" not in record and not required:
        return
    keys = [f"s{s}" for s in SEEDS] if model == "ours" else ["joint_a", "joint_b"]
    expected = {f"{k}_{fold}.npz" for k in keys}
    require(record.get("fold") == fold and set(record.get("members", {})) == expected,
            "Missing or wrong MOST members")
    for file in expected:
        require(sha(directory / file) == record["members"][file], "Changed MOST member")


def run(config, out):
    paths = roots(config, out)
    rows = []
    for ds in ("most", "oai"):
        out.track(ds, config[ds])
    labels_key = None
    for k in ("ours", "tiulpin2020"):
        directory = config["most_oarsi"][k]
        meta = read(out.track(f"most/{k}/run", directory / "run.json"))
        if "refit" in config:
            require(meta["model"] == k and not meta.get("mode") and "paper_members" not in meta,
                    "Use strict refit predictions")
        require(meta["h5"] == out.sources["most"] and meta["protocol"] == PORTABLE_SHA256
                and (labels_key is None or labels_key == meta["labels"]), "MOST input mismatch")
        labels_key = meta["labels"]
        for f, record in zip(FOLDS, meta["folds"], strict=True):
            check_members(directory, k, f, record, required="refit" in config)
            if "refit" in config:
                if k == "ours":
                    filename = f"train/best_model_avg_kappa_fold{f}.pth"
                    expected = [sha(paths["ours/kl_oarsi"] / filename)]
                else:
                    expected = read(paths["tiulpin2020/kl_oarsi"] / "most/metrics.json")["checkpoints"][f-1]
                require(record["weights"] == expected and record["replay"]["changed"] == 0,
                        "Wrong MOST model or changed KL predictions")
            if k == "ours" and "members" in record:
                require(config["most_seeds"] == directory, "Unexpected member directory")
            name = f"test_pred_fold{f}.npz"
            require(sha(directory / name) == record["prediction"]
                    and sha(paths[k + "/kl_oarsi"] / "most" / name) == record["reference"],
                    "Inconsistent MOST model or reference")
    for ds, ids, truth in labels(config):
        fits = [(oai(paths, config, out, ids, truth, f) if ds == "oai"
                 else most(config, out, ids, truth, f)) for f in FOLDS]
        summary, confusion = summarize(ds, truth, fits)
        rows.extend(summary)
        if ds == "oai":
            out.write("oarsi_confusion", confusion)
    out.write("oarsi_classification", rows)
    out.settings.update(missing=-999, sd_ddof=0, mil_seeds=SEEDS, tiulpin2020="mean logits")
