"""Match study IDs to bilateral source radiographs, independent of PNG grade folders.

Copied unchanged from kneeoa.methods.densenet_drs.sources (feature/christine-baselines, c48ce20),
itself copied from kneeoa.methods.tiulpin2020.sources (feature/tiulpin2020, b4eb654).
"""

from collections import defaultdict
from pathlib import Path

import h5py

from kneeoa.data.cv_protocol import load_protocol
from kneeoa.evaluation.cohorts import verify


def cohort(dataset, h5=None):
    if dataset == "oai":
        protocol = load_protocol()
        labels = dict(protocol["ordered_eligible"])
        for name, split in [("oai_dev", "pool_ids"), ("oai", "test_ids")]:
            ids = protocol[split]
            verify(name, "kl", ids, [labels[k] for k in ids])
        return labels, None
    if h5 is None:
        raise ValueError("MOST requires --h5 pointing to the shared MOST reference")
    with h5py.File(h5, "r") as hf:
        labels = {k: int(hf[k]["kl_grade"][0]) for k in hf if k.endswith(("_L", "_R"))}
        subjects, stems = (hf[k].asstr()[:] for k in ("subject_ids", "image_ids"))
        records = list(zip(subjects, stems, strict=True))
    if len(set(subjects)) != len(records):
        raise ValueError("Ambiguous MOST image metadata")
    labels = {k: v for k, v in labels.items() if v not in (-999, 8, 9)}
    verify("most", "kl", labels, labels.values())
    return labels, dict(records)


def index_sources(images, points, records):
    if not images.is_dir() or not points.is_dir():
        raise FileNotFoundError("Check --images and --points directories")
    index = defaultdict(list)
    if records is None:
        for pattern in ("*.dcm", "*/*.dcm"):
            for path in images.glob(pattern):
                if path.is_file():
                    index[path.stem].append((path, points / path.stem))
    else:
        # Match the H5 subject AND image stem. Never select the first available PNG.
        for folder in points.iterdir():
            if not folder.is_dir():
                continue
            for sub in folder.iterdir():
                if not sub.is_dir() or sub.name not in records:
                    continue
                stem = records[sub.name]
                if not stem or Path(stem).name != stem:
                    raise ValueError("Invalid MOST image ID")
                views = [
                    p.name
                    for p in sub.iterdir()
                    if p.is_dir() and p.name.startswith("PA")
                ]
                view = next((v for v in ("PA10", "PA05", "PA15") if v in views), None)
                for v in [view] if view else views:
                    base = sub / v / stem
                    if any((sub / v / f"{stem}_{s}.pts").exists() for s in "LR"):
                        path = images / folder.name / sub.name / v / (stem + ".dcm")
                        index[folder.name[:5]].append((path, base))
    return index
