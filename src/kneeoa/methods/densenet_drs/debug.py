"""Local real-data check of the DenseNet-DRS flow on all five folds.

A --sample ROI cache keeps only the knees you have locally, so each fold trains
and validates on its own local knees and every fold model predicts the local
OAI test knees. Debug runs write to $KNEEOA_RUNS/densenet_drs_debug by default
and skip the full-cohort checks of the shared evaluator. Never use them for the study.

This lists, per fold, how many local knees you have and which patients to copy
(DICOM and both BoneFinder .pts files) for a fold that has none:

    python -m kneeoa.methods.densenet_drs.debug --images data/OAI/V00
"""
import argparse
from pathlib import Path

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import fold_ids, load_protocol

RUNS_DEBUG = RUNS / "densenet_drs_debug"


def patient(key):
    return key.rsplit("_", 1)[0]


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
        parts = dict(zip(("train", "validation", "test"), fold_ids(protocol, fold)))
        count = {name: sum(patient(k) in have for k in ids) for name, ids in parts.items()}
        print(f"fold {fold}: {count['train']} train, {count['validation']} validation, {count['test']} test knees")
        for name, ids in parts.items():
            if not count[name]:
                ok = False
                print(f"    copy one of these {name} patients:", " ".join(dict.fromkeys(map(patient, ids[:6]))))
    print("Ready for all five folds." if ok else "Copy the patients above, then rerun this check.")


if __name__ == "__main__":
    main()
