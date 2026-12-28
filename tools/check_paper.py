"""Audit a full private proof against the frozen numerical reference and author assets."""
import argparse
import json
from pathlib import Path

from kneeoa.numerics.reference import check
from kneeoa.publication.inventory import paper_assets
from kneeoa.publication.release import STAGES, confirm, statistics


def audit(numbers, reference, assets, proof):
    if assets.resolve() == proof.resolve():
        raise ValueError("Use the independent author proof")
    record = confirm(assets, proof)
    if record.get("refit") or record["sources"] != statistics(numbers, reference):
        raise ValueError("Asset build refers to different numerical inputs")
    results = {}
    for stage in STAGES:
        results.update(check(numbers / stage, reference, stage))
    names = paper_assets()
    return {
        "stages": len(STAGES),
        "files": len(results),
        "rows": sum(r["rows"] for r in results.values()),
        "numeric_cells": sum(r["numbers"] for r in results.values()),
        "max_abs_error": max(r["max_abs_error"] for r in results.values()),
        "matched_tables": sum(n.endswith(".tex") for n in names),
        "matched_figures": sum(n.endswith(".pdf") for n in names),
        "comparisons": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("numbers", "reference", "assets", "proof"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
