"""Local real-data check of the HCGN flow on all five folds.

A --sample ROI cache keeps only the knees you have locally, so each fold trains
and validates on its own local knees and every fold model predicts the local
OAI test knees. Debug runs write to $KNEEOA_RUNS/hcgn_debug and skip the
full-cohort checks of the shared evaluator. Never use debug outputs for the study.

This command lists, per fold, how many local knees you have and, for a fold
without training or validation knees, which patients to copy (DICOM and both
BoneFinder .pts files):

    python -m kneeoa.methods.hcgn.debug --images data/OAI/V00
"""
import argparse
from pathlib import Path

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import fold_ids, load_protocol

RUNS_DEBUG = RUNS / "hcgn_debug"


def patients(ids):
    """Patient IDs in frozen order, without repeats."""
    return list(dict.fromkeys(k.rsplit("_", 1)[0] for k in ids))


def local_patients(images, points):
    """Patients with a DICOM and both knee landmark files."""
    dicoms = {x.stem for x in images.glob("*.dcm")} | {x.stem for x in images.glob("*/*.dcm")}
    return {p for p in dicoms if all((points / f"{p}_{s}.pts").is_file() for s in "LR")}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", type=Path, required=True, help="local DICOM folder")
    p.add_argument("--points", type=Path, help="default: <images>/bonefinder_pts")
    args = p.parse_args()
    protocol = load_protocol()
    have = local_patients(args.images, args.points or args.images / "bonefinder_pts")
    ok = True
    for fold in range(1, 6):
        train, val, test = fold_ids(protocol, fold)
        count = {name: sum(k.rsplit("_", 1)[0] in have for k in ids)
                 for name, ids in (("train", train), ("val", val), ("test", test))}
        print(f"fold {fold}: {count['train']} train, {count['val']} validation, {count['test']} test knees")
        if not count["val"]:
            ok = False
            print(f"    copy one of these fold-{fold} validation patients:", " ".join(patients(val)[:3]))
        if not count["train"]:
            ok = False
            print("    copy a patient from another fold's validation set")
    if not count["test"]:
        ok = False
        print("    copy one of these test patients:", " ".join(patients(protocol["test_ids"])[:3]))
    cohort = {k.rsplit("_", 1)[0] for k, _ in protocol["ordered_eligible"]}
    if have - cohort:
        print("Not in the study cohort (ignored):", " ".join(sorted(have - cohort)))
    print("Ready for all five folds." if ok else "Copy the patients above, then rerun this check.")


if __name__ == "__main__":
    main()
