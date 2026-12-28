"""Pinned aggregate inventory. The private reference directory contains no per-knee data."""
import csv
import json
import math
from pathlib import Path

from kneeoa.methods.ours.p0 import sha

INVENTORY = Path(__file__).with_name("reference.json")


def compare_rows(actual, expected, atol=1e-10):
    """Compare all cells including row keys, counts and empty fields in canonical order."""
    error = 0.
    numeric = 0
    if len(actual) != len(expected) or not expected:
        raise ValueError("Wrong number of rows")
    for i, (a, b) in enumerate(zip(actual, expected, strict=True), 1):
        if a.keys() != b.keys() or None in a or None in b:
            raise ValueError("Wrong fields")
        for k, v in b.items():
            if v is None or a[k] is None:
                raise ValueError(f"Incomplete row {i}")
            try:
                x, y = float(a[k]), float(v)
            except ValueError:
                if a[k] != v:
                    raise ValueError(f"Label mismatch at row {i}, column {k}")
                continue
            delta = abs(x - y)
            if not math.isfinite(delta) or delta > atol:
                raise ValueError(f"Numeric mismatch at row {i}, column {k}: {delta}")
            error = max(error, delta)
            numeric += 1
    return dict(rows=len(actual), numbers=numeric, max_abs_error=error)


def check(root, reference, stage):
    results = {}
    for name, item in json.loads(INVENTORY.read_text())["artifacts"].items():
        if item["stage"] != stage:
            continue
        baseline = reference / name
        if sha(baseline) != item["sha256"]:
            raise ValueError(f"Unexpected reference for {name}")
        with (root / name).open(newline="") as one, baseline.open(newline="") as two:
            try:
                results[name] = compare_rows(list(csv.DictReader(one)), list(csv.DictReader(two)))
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
    if not results or set(results) != {p.name for p in root.glob("*.csv")}:
        raise ValueError(f"Incomplete or unexpected reference outputs for {stage}")
    return results
