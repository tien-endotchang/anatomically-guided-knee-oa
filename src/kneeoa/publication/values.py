"""Select the study endpoints from verified aggregates, without any typesetting."""

import csv
from math import isfinite
from statistics import mean

from kneeoa.numerics.archives import FEATURES
from kneeoa.numerics.bundle import require
from kneeoa.numerics.resampling import DRAWS

MODELS = ("Tiulpin 2020 A", "Tiulpin 2020 B", "Ours", "Tiulpin 2020", "Ours")
METHODS = ("KL-only", "Joint", "Tiulpin 2018")
METRICS = ("sparseness", "faithfulness", "avg_sensitivity", "random_logit_ssim")


def one(rows, **keys):
    matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    require(len(matches) == 1, f"Expected one result for {keys}")
    return matches[0]


def score(row, peers, column, sd=None, higher=True):
    value = float(row[column])
    best = (max if higher else min)(float(p[column]) for p in peers)
    return {
        "value": value,
        "best": abs(value - best) < 1e-10,
        "sd": float(row[sd]) if sd else None,
    }


def interval(r, prefix=""):
    delta, low, high = [float(r[prefix + k]) for k in ("delta", "low", "high")]
    require(
        all(isfinite(v) for v in (delta, low, high)),
        "Non-finite estimate or confidence limit",
    )
    require(low <= high, "Reversed percentile interval")
    return {"delta": delta, "low": low, "high": high}


def cohort(rows, data):
    for label, group in zip(
        ("train", "oai", "most"),
        ("Train/Val (OAI)", "Test (OAI)", "Test (MOST)"),
        strict=True,
    ):
        for grade in ("0", "1", "2", "3", "4", "Missing"):
            row = one(rows["cohort_distribution"], Data=group, Grade=grade)
            for key in ("Participants", "Knees"):
                require(
                    data.setdefault(f"{label}/{key}", int(row[key])) == int(row[key]),
                    "Denominator changed",
                )
            for k in ("KL", *FEATURES):
                num = row[k.upper()]
                data[f"{label}/{grade}/{k}"] = None if num == "NA" else int(num)
    for r in rows["split_summary"]:
        for key in ("train", "val", "test"):
            data[f"split/{r['fold']}/{key}"] = [
                int(r[key + "_" + k]) for k in ("people", "knees")
            ]
        require(
            all(
                int(r[k + "_overlap"]) == 0
                for k in ("train_val", "train_test", "val_test")
            ),
            "Participant overlap",
        )
    for r in rows["loss_summary"]:
        for k in ("kl_acc", "kl_f1", "kl_qwk", "oarsi_qwk", "seven_qwk"):
            data[f"loss/{r['weight']}/{k}"] = {
                "value": float(r[k + "_mean"]),
                "sd": float(r[k + "_sd"]),
                "best": False,
            }


def classification(rows, data):
    for r in rows["kl_classification"]:
        panel = "single" if r["Members"] == "1" else "ensemble"
        task = "KL" if r["Training"] == "KL only" else "Joint"
        key = f"{panel}/{r['Model']}/{task}"
        group = [v for v in rows["kl_classification"] if v["Panel"] == r["Panel"]]
        for col in ("Parameters", "Input_KiB"):
            data[f"{key}/{col}"] = score(r, group, col, higher=False)
        if panel == "ensemble":
            data[f"{key}/members"] = int(r["Members"])
        for ds in ("OAI", "MOST"):
            for metric in ("Accuracy", "Weighted_F1", "QWK"):
                tag = f"{ds}_{metric}"
                data[f"{key}/{tag}"] = score(r, group, tag + "_mean", tag + "_sd")
    for ds in ("oai", "most"):
        paired = one(
            rows["kl_paired"], cohort=ds, first="kl_oarsi_seed42", minus="kl_seed42"
        )
        require(
            int(paired["draws"]) == 10000
            and int(paired["knees"]) == data[ds + "/Knees"],
            "Wrong KL pairing",
        )
        data[f"{ds}/paired"] = {
            k: float(paired[v])
            for k, v in zip(
                ("delta", "low", "high"),
                ("delta_points", "lower95", "upper95"),
                strict=True,
            )
        }
        for h in FEATURES:
            key = f"{ds}/{h}"
            candidates = [
                r
                for r in rows["oarsi_classification"]
                if r["dataset"] == ds and r["head"] == h
            ]
            for i, m in enumerate(MODELS):
                panel = "Single" if i < 3 else "Ensemble"
                peers = [r for r in candidates if r["panel"] == panel]
                r = one(peers, model=m)
                require(len(peers) == (3 if i < 3 else 2), "Incomplete model group")
                require(
                    data.setdefault(key + "/n", int(r["n"])) == int(r["n"]),
                    "Unequal OARSI support",
                )
                for metric in ("acc", "weighted_f1", "qwk"):
                    data[f"{key}/{i}/{metric}"] = score(
                        r, peers, metric, metric + "_sd"
                    )
                base = one(
                    rows["constant_predictors"],
                    dataset=ds,
                    feature=h.upper(),
                    model=m,
                    panel=panel,
                )
                require(
                    r["n"] == base["n"]
                    and abs(float(base["accuracy"]) - float(r["acc"])) < 1e-10,
                    "Unmatched OARSI baseline",
                )
                if not i:
                    data[key + "/zero"] = float(base["zero_accuracy"])
                    data[key + "/mode"] = [
                        int(base["majority_grade"]),
                        float(base["majority_accuracy"]),
                    ]


def anatomical(rows, data):
    for h in ("JSN", "OS", *(k.upper() for k in FEATURES)):
        filters = {"feature": h, "group": "2-4"}
        r = one(rows["coverage_rho"], **filters)
        native = one(rows["anatomical_correlations"], **filters)
        require(
            all(r[k] == native[k] for k in ("knees", "people")), "Unmatched coverage"
        )
        data[f"{h}/support"] = [int(r["knees"]), int(r["people"])]
        for rule in ("native", "common"):
            key = f"{h}/{rule}"
            models = ("KL", "Joint", "Tiulpin")
            values = [float(r[m + "_" + rule]) for m in models]
            for m, v in zip(models, values, strict=True):
                if rule == "native":
                    require(
                        abs(v - float(native[m + "_original"])) < 1e-12,
                        "Wrong normalization",
                    )
                data[f"{key}/{m}"] = {"value": v, "best": v == max(values)}
            for i in (0, 2):
                match = filters | {"model_a": "Joint", "model_b": METHODS[i]}
                pair = one(rows["coverage_paired"], **match)
                require(
                    int(pair[rule + "_finite_draws"]) == DRAWS, "Incomplete bootstrap"
                )
                ci = interval(pair, rule + "_")
                require(
                    abs(ci["delta"] - values[1] + values[i]) < 1e-12, "Wrong contrast"
                )
                if rule == "native":
                    comp = one(rows["anatomical_contrasts"], rule="original", **match)
                    require(
                        all(abs(ci[k] - float(comp[k])) < 1e-12 for k in ci),
                        "Mismatched native interval",
                    )
                data[f"{key}/vs{models[i]}"] = ci


def quantus(rows, data):
    for group in ("all", "2-4"):
        for j, metric in enumerate(METRICS):
            key = f"{group}/{metric}"
            match = {"group": group, "metric": metric}
            peers = [one(rows["quantus_summary"], model=m, **match) for m in METHODS]
            for r in peers:
                m = r["model"]
                data[f"{key}/{m}"] = score(r, peers, "mean", "fold_sd", higher=j < 2)
                if group == "2-4":
                    for field in ("knees", "people"):
                        n = int(r["eligible_" + field])
                        require(
                            data.setdefault("2-4/" + field, n) == n,
                            "Inconsistent KL 2–4 support",
                        )
                if group == "all":
                    require(
                        int(r["eligible_knees"]) == data["oai/Knees"]
                        and int(r["eligible_people"]) == data["oai/Participants"],
                        "Wrong Quantus cohort",
                    )
                if m != "Joint":
                    pair = one(
                        rows["quantus_contrasts"], model_a="Joint", model_b=m, **match
                    )
                    require(
                        int(pair["finite_draws"]) == DRAWS,
                        "Incomplete Quantus bootstrap",
                    )
                    ci = interval(pair)
                    require(
                        abs(ci["delta"] - float(peers[1]["mean"]) + float(r["mean"]))
                        < 1e-10,
                        "Wrong Quantus contrast",
                    )
                    data[f"{key}/vs{m}"] = ci
            for fold in range(1, 6):
                ns = {
                    int(
                        one(rows["quantus_folds"], fold=str(fold), model=m, **match)[
                            "n"
                        ]
                    )
                    for m in METHODS
                }
                require(len(ns) == 1, "Different valid knees across methods")
                n = ns.pop()
                if metric == "faithfulness":
                    data[f"{group}/valid/{fold}"] = n
                    if group == "all":
                        audit = one(
                            rows["quantus_validity"],
                            metric="per_fit",
                            index=str(fold - 1),
                        )
                        require(int(audit["value"]) == n, "Wrong valid count")
                else:
                    require(
                        n == int(peers[0]["eligible_knees"]),
                        "Update Table V denominator",
                    )
    ns = [data[f"all/valid/{i}"] for i in range(1, 6)]
    data["valid/min"] = min(ns)
    data["valid/max"] = max(ns)


def agreement(rows, data):
    for i, model in enumerate(("KL-only", "Joint", "KL-only (3)", "Joint (3)")):
        row = one(rows["kl_summary"], model=model)
        for name in ("OAI", "MOST", "MOST_standardized"):
            for metric in ("acc", "qwk"):
                key = f"{name}_{metric}"
                data[f"agreement/{i}/{key}"] = float(row[key])


def grid(rows, data):
    for head in FEATURES:
        row = one(rows["grid_comparison"], task="kl_oarsi", head=head)
        values = {k: float(row[f"{k}_kappa_mean"]) for k in ("grid", "anatomical")}
        for name, value in values.items():
            data[f"grid/{head}/{name}"] = {"value": value, "best": value == max(values.values())}
        delta = float(row["delta"])
        require(abs(values["anatomical"] - values["grid"] - delta) < 1e-9, "Wrong feature delta")
        data[f"grid/{head}/delta"] = delta
    for task in ("kl", "kl_oarsi", "macro"):
        panel = rows["grid_comparison"]
        macro = task == "macro"
        selected = (
            [one(panel, task="kl_oarsi", head=h) for h in FEATURES]
            if macro
            else [one(panel, task=task, head="kl")]
        )
        ci = interval(
            one(rows["grid_contrasts"], contrast="OARSI macro")
            if macro
            else selected[0]
        )
        data[f"grid/{task}/paired"] = ci
        for metric in ("kappa",) if macro else ("acc", "f1", "kappa"):
            values = {
                k: mean(float(v[f"{k}_{metric}_mean"]) for v in selected)
                for k in ("grid", "anatomical")
            }
            for k, v in values.items():
                data[f"grid/{task}/{k}/{metric}"] = {
                    "value": v,
                    "best": v == max(values.values()),
                }
            if metric == "kappa":
                require(
                    abs(values["anatomical"] - values["grid"] - ci["delta"]) < 1e-9,
                    "Wrong Grid41 direction",
                )


def table_fields(results):
    """Separate prose-only KL intervals and group the twelve S3 reference modes."""
    fields = results.copy()
    modes = {}
    for ds in ("oai", "most"):
        fields.pop(ds + "/paired")
        for feature in FEATURES:
            modes[(ds, feature)] = fields.pop(f"{ds}/{feature}/mode")
    fields["constant/modes"] = modes
    return fields


def collect(numbers):
    rows = {}
    for path in numbers.glob("*/*.csv"):
        with path.open(newline="") as stream:
            rows[path.stem] = list(csv.DictReader(stream))
    data = {}
    for build in (cohort, classification, anatomical, quantus, grid, agreement):
        build(rows, data)
    return data
