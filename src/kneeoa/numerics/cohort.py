"""Cohort accounting and descriptive constant-grade comparators."""
from collections import Counter
import csv

import numpy as np

from kneeoa.data.cv_protocol import load_protocol
from kneeoa.evaluation.cohorts import distribution
from kneeoa.reporting.distribution import COLUMNS, COHORTS, paper_rows
from .bundle import require, verify


def splits(cv):
    def people(keys):
        return {k[:-2] for k in keys}

    seen = []
    test = cv["test_ids"]
    for i, fold in enumerate(cv["folds"], 1):
        train, val = fold["train"], fold["val"]
        require(Counter(train + val) == Counter(cv["pool_ids"]), "Wrong training pool")
        seen.extend(val)
        a, b, c = people(train), people(val), people(test)
        overlap = [len(a & b), len(a & c), len(b & c)]
        require(not any(overlap), "Participant in multiple partitions")
        yield dict(fold=i, train_people=len(a), train_knees=len(train), val_people=len(b),
                   val_knees=len(val), test_people=len(c), test_knees=len(test),
                   train_val_overlap=overlap[0], train_test_overlap=overlap[1], val_test_overlap=overlap[2])
    require(Counter(seen) == Counter(cv["pool_ids"]), "Validation membership drift")


def constants(rows, bins):
    for r in rows:
        h, ds, n = r["head"], r["dataset"], int(r["n"])
        v = np.array(bins[ds, h])
        require(v.sum() == n and (v > 0).all(), "Different label masks")
        zero, mode = 100 * v[0] / n, 100 * v.max() / n
        yield dict(dataset=ds, feature=h.upper(), n=n, **{f"grade_{i}": x for i, x in enumerate(v)},
                   zero_accuracy=zero, majority_grade=v.argmax(), majority_accuracy=mode,
                   constant_qwk=0., model=r["model"], panel=r["panel"], members=r["members"],
                   accuracy=r["acc"], accuracy_sd=r["acc_sd"], qwk=r["qwk"], qwk_sd=r["qwk_sd"],
                   acc_minus_zero=float(r["acc"]) - zero, acc_minus_majority=float(r["acc"]) - mode)


def run(config, out):
    out.write("split_summary", splits(load_protocol()))
    for ds in ("most", "oai"):
        out.track(ds, config[ds])
    counts = {}
    data = list(distribution(config["oai"], config["most"], participants=counts))
    totals = {label: counts[key] for key, label in COHORTS.items()}
    out.write("cohort_distribution", (
        dict(Data=label, Participants=totals[label], Knees=n, Grade=g,
             **dict(zip((h.upper() for h in COLUMNS), row, strict=True)))
        for label, n, g, *row in paper_rows(data)))
    other = out.root.parent / "oarsi"
    meta = verify(other)
    require(meta["stage"] == "oarsi" and all(out.sources[k] == meta["sources"][k] for k in ("oai", "most")),
            "OARSI results from different cohorts")
    source = out.track("oarsi", other / "oarsi_classification.csv")
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({(r["dataset"], r["head"], r["panel"], r["model"]) for r in rows}) == 60,
            "Incomplete OARSI comparison")
    out.write("constant_predictors", constants(rows, {(d, h): bins[:4] for d, _, h, *bins in data}))
