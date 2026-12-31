"""Post hoc sensitivity of MOST QWK to overlapping bilateral landmark ranges."""

import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path

import h5py
import numpy as np

from kneeoa.methods.tiulpin2020.roi import bilateral, orientation
from kneeoa.methods.tiulpin2020.sources import cohort, index_sources

from .archives import FEATURES, FOLDS, MODELS, load, prediction, roots
from .bundle import Bundle, paths, require, verify
from .kl import scores
from .oarsi import JOINT, labels, most


def screening(points, records, participants):
    """Use the study's image selection and both sets of 74 landmarks before KL filtering."""
    # Only the point paths from this shared index are needed. No DICOM is opened.
    index = index_sources(points, points, records)
    flagged = set()
    digest = sha256()
    for person in sorted(participants):
        candidates = index.get(person, [])
        require(len(candidates) == 1, "Expected one bilateral source per MOST participant")
        sides = bilateral(candidates[0][1])
        digest.update(person.encode() + b"\0")
        for side in "LR":
            digest.update(sides[side].astype("<f8").tobytes())
        if orientation(sides) == "overlap_x":
            flagged.add(person)
    return flagged, digest.hexdigest()


def rescore(y, predictions, omitted, classes):
    """Calculate two five-fold means on matched reference labels, in QWK points."""
    valid = y != -999
    require(omitted.dtype == bool and omitted.shape == y.shape, "Invalid exclusion mask")
    require(len(predictions) == len(FOLDS), "Expected five folds")
    require(np.isin(y[valid], np.arange(classes)).all(), "Invalid reference grade")

    for pred in predictions:
        require(pred.shape == y.shape and pred.dtype.kind in "iu"
                and np.isin(pred, np.arange(classes)).all(),
                "Invalid or misaligned predictions")

    def mean_qwk(mask):
        values = []
        for pred in predictions:
            cells = classes * y[mask].astype(int) + pred[mask]
            matrix = np.bincount(cells, minlength=classes**2).reshape(classes, classes)
            values.append(scores(matrix)["qwk"])
        return float(np.mean(values))

    before = mean_qwk(valid)
    after = mean_qwk(valid & ~omitted)
    return dict(knees=int(valid.sum()), excluded=int((valid & omitted).sum()),
                original_qwk=before, restricted_qwk=after, delta=after - before)


def reference_scores(numbers):
    """Key the primary estimates by feature and unambiguous study model key."""
    def rows(stage, file):
        with (numbers / stage / file).open(newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["dataset"] == "most"]

    kl = rows("kl", "kl_error_summary.csv")
    aux = rows("oarsi", "oarsi_classification.csv")
    expected = {}
    for model in MODELS:
        for row in kl:
            if row["model"] == model.title:
                expected["kl", model.key] = int(row["knees"]), float(row["qwk_mean"])
    for model in JOINT:
        for row in aux:
            if row["model"] == model.label and int(row["members"]) == len(model.parameters):
                expected[row["head"], model.key] = int(row["n"]), float(row["qwk"])
    keys = {("kl", m.key) for m in MODELS}
    keys.update((head, m.key) for head in FEATURES for m in JOINT)
    require(set(expected) == keys and len(kl) + len(aux) == len(keys),
            "Incomplete MOST reference scores")
    return expected


def run(config, numbers, points, destination):
    stages = {s: verify(numbers / s) for s in ("kl", "oarsi")}
    expected = reference_scores(numbers)
    out = Bundle(destination, "most_overlap")
    if "refit" in config:
        from kneeoa.refits import identity
        out.settings["refit"] = identity(config["refit"])
    for stage, meta in stages.items():
        require(meta["settings"].get("refit") == out.settings.get("refit"),
                "Mixed paper and refit inputs")
        out.track("primary/" + stage, numbers / stage / "manifest.json")

    folders = roots(config, out)
    h5 = out.track("most", config["most"])
    grades, records = cohort("most", h5)
    with h5py.File(h5, "r") as hf:
        left, right = ({k[:-2] for k in hf if k.endswith("_" + s)} for s in "LR")
    require(left == right and left, "Incomplete bilateral MOST cohort")
    flagged, digest = screening(points, records, left)
    out.sources["landmarks"] = digest
    ids = np.array(sorted(grades))
    mask = np.array([key[:-2] in flagged for key in ids])
    y = np.array([grades[key] for key in ids])
    rows = []

    def add(head, model, truth, predictions):
        result = rescore(truth, predictions, mask, 5 if head == "kl" else 4)
        n, score = expected.pop((head, model.key))
        require(n == result["knees"] and abs(result["original_qwk"] - score) < 1e-10,
                "Original MOST QWK or support differs from the primary analysis")
        rows.append(dict(feature=head.upper(), configuration=model.key, **result))

    for model in MODELS:
        preds = []
        for fold in FOLDS:
            name = folders[model.key] / "most" / f"test_pred_fold{fold}.npz"
            data = load(name, f"{model.key}/most/{fold}", out, ids)
            preds.append(prediction(data, "kl", y))
        add("kl", model, y, preds)

    aux_ids, truth = next((keys, t) for ds, keys, t in labels(config) if ds == "most")
    require(np.array_equal(aux_ids, ids), "Unpaired MOST cohorts")
    fits = [most(config, out, ids, truth, fold) for fold in FOLDS]
    for head in FEATURES:
        for model in JOINT:
            add(head, model, truth[head], [fit[head, model.key] for fit in fits])

    require(not expected, "Missing sensitivity comparisons")
    # Originals must be the same archives, even if replacements happen to score equally.
    for key, value in out.sources.items():
        if key not in ("primary/kl", "primary/oarsi", "landmarks"):
            originals = {s["sources"][key] for s in stages.values() if key in s["sources"]}
            require(originals == {value}, "Prediction or cohort input changed: " + key)
    out.settings.update(participants=len(left), flagged_participants=len(flagged),
                        unit="QWK x 100", delta="restricted minus original", folds=len(FOLDS))
    out.write("most_overlap", rows)
    out.finish(None)
    print(f"Overlapping ranges in {len(flagged)} of {len(left)} participants")
    for group in ("KL", "OARSI"):
        selected = [r for r in rows if (r["feature"] == "KL") == (group == "KL")]
        counts = ", ".join(str(n) for n in sorted({r["excluded"] for r in selected}))
        change = max(abs(r["delta"]) for r in selected)
        print(f"{group}: excluded knees {counts}, {len(selected)} comparisons, "
              f"largest absolute QWK change {change:.2f} points")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Primary numerical input JSON")
    parser.add_argument("--numbers", type=Path, required=True, help="Verified KL and OARSI stage root")
    parser.add_argument("--points", type=Path, required=True, help="Bilateral MOST M00 landmark tree")
    parser.add_argument("--out", type=Path, required=True, help="Separate private output root")
    args = parser.parse_args()
    destination = args.out.resolve()
    config = paths(args.config)
    target = destination / "most_overlap"
    def inputs(settings):
        for source in settings.values():
            if isinstance(source, dict):
                yield from inputs(source)
            else:
                yield source

    for source in (args.numbers.resolve(), args.points.resolve(), *inputs(config)):
        require(not target.is_relative_to(source) and not source.is_relative_to(target),
                "Keep overlap results separate from primary inputs and numbers")
    run(config, args.numbers, args.points, destination)


if __name__ == "__main__":
    main()
