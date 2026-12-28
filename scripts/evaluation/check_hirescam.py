"""Verify a new HiResCAM release against the private 902-DICOM replay. No identifiers printed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kneeoa.explainability.release import FILES, METRICS, verify
from kneeoa.methods.ours.p0 import read, sha


def compare(root, reference):
    verify(root)
    def check(name, keys, columns, count, tol, *, prior=None, rename=None, exact=()):
        def load(path):
            t = pd.read_csv(path)
            if "metric" in keys:
                t = t.loc[t.metric.isin(METRICS)]
            if len(t) != count or t.duplicated(keys).any():
                raise ValueError(f"Expected {count} unique records in {name}")
            return t.set_index(keys).sort_index()
        a = load(root / "statistics" / (name + ".csv"))
        b = load(reference / ((prior or name) + ".csv")).rename(columns=rename or {})
        pd.testing.assert_index_equal(a.index, b.index)
        for col in exact:
            np.testing.assert_array_equal(a[col], b[col])
        d = (a[columns] - b[columns]).abs()
        np.testing.assert_allclose(a[columns], b[columns], atol=tol, rtol=0, equal_nan=True)
        print(f"{name}: {len(a)} rows, max absolute difference {d.max().max():.3g}")

    iv = ["group", "panel", "feature", "knees", "people"]
    v = ["group", "metric"]
    gap = ["model_a", "model_b"]
    check("Table_IV", iv, [m+"_"+s for s in ("original", "mean", "max")
                           for m in ("KL", "Joint", "Tiulpin")], 32, 1e-12)
    check("IV_model_differences", iv + ["rule"] + gap, ["delta", "low", "high"], 288, 1e-12)
    check("IV_scaling", iv + ["model", "contrast"], ["delta", "low", "high"], 288, 1e-12)
    check("Table_V", v + ["model"], ["mean", "fold_sd"], 60, 1e-6,
          exact=["eligible_knees", "eligible_people", "valid_pairs", "valid_knees", "valid_people"])
    check("Table_V_folds", v + ["model", "fold"], ["value"], 300, 1e-6,
          prior="V_fold_comparison", exact=["n"])
    check("V_model_differences", v + gap, ["delta", "low", "high"], 60, 1e-6,
          rename={"a_minus_b": "delta"})
    audit = pd.read_csv(root / "statistics/V_targets.csv")
    if (len(audit) != 15 or audit.duplicated(["fold", "model"]).any()
            or not (audit.matched_targets == 1794).all()):
        raise ValueError("Incomplete target audit")
    print(f"Verified {audit.matched_targets.sum()} targets, {audit.maps_over_002.sum()} local peaks over 0.02")


def compare_previous(root, previous):
    """Check figures and rounded estimates against the pre-cleanup HiResCAM proof."""
    current, prior = verify(root), verify(previous)
    exact = [
        *(f"figures/Figure_{i}.{ext}" for i in (6, 7) for ext in ("pdf", "png")),
        "supplementary/Figure_6_A.pdf",
        "statistics/Figure_6_selection.csv", "statistics/display_check.csv",
        "statistics/Table_IV.csv", "statistics/IV_model_differences.csv",
        "statistics/IV_scaling.csv",
    ]
    for name in exact:
        if current["artifacts"][name] != prior["artifacts"][name]:
            raise ValueError(f"Changed figure or anatomical analysis: {name}")
    for name, columns in (("Table_V", ["mean", "fold_sd"]), ("Table_V_folds", ["value"]),
                          ("V_model_differences", ["delta", "low", "high"])):
        a, b = [pd.read_csv(d / "statistics" / (name + ".csv")) for d in (root, previous)]
        pd.testing.assert_frame_equal(a.drop(columns=columns), b.drop(columns=columns), check_exact=True)
        np.testing.assert_allclose(a[columns], b[columns], atol=1e-6, rtol=0, equal_nan=True)
        pd.testing.assert_frame_equal(a[columns].round(4), b[columns].round(4), check_exact=True)
    print("Verified Figure 6B, Figure 7, display control, selection, Table IV and Table V")


def compare_combined(root, combined, baseline):
    """Keep the classification, MOST, model inventory and Grid41 release artifacts byte-identical."""
    info = verify(root)
    if any(sha(combined / p) != info["artifacts"][p] for p in FILES if p != "Review.tex"):
        raise ValueError("Combined review contains different HiResCAM assets")
    names = [
        "results.json", "csv/models.csv", "tables/Grid41_text.tex",
        *(f"tables/Table_{i}.tex" for i in ("I", "II", "III", "III_OAI", "VI")),
        *(f"csv/Table_{i}.csv" for i in ("I", "II", "III", "III_OAI")),
        *(f"csv/Grid41{s}.csv" for s in ("", "_contrasts", "_folds", "_recall")),
        *(f"distribution/table_i.{ext}" for ext in ("csv", "png", "tex")),
        *(f"supplementary/Table_S{i}.tex" for i in range(10, 14)),
        *(f"{folder}/Figure_{i}.{ext}" for i in (4, 5)
          for folder, ext in (("csv", "csv"), ("figures", "pdf"), ("figures", "tex"))),
        *(f"statistics/{name}.csv" for name in ("CPU_boundary", "KL_replay", "MOST_folds",
                                               "diagnostics", "folds", "paired_comparisons")),
    ]
    def verified_outputs(directory):
        recorded = read(directory / "provenance.json")["outputs"]
        for name in names:
            if sha(directory / name) != recorded[name]:
                raise ValueError(f"Output changed after the proof was built: {name}")
        return recorded

    current = verified_outputs(combined)
    original = verified_outputs(baseline)
    for name in names:
        if current[name] != original[name]:
            raise ValueError(f"Classification or Grid41 regression: {name}")
    print(f"Verified {len(names)} unchanged classification, MOST and Grid41 outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--previous", type=Path, help="Earlier verified HiResCAM output")
    parser.add_argument("--combined", type=Path, help="New full combined manuscript proof")
    parser.add_argument("--baseline", type=Path, help="Original release proof with MOST and Grid41")
    args = parser.parse_args()
    if bool(args.combined) != bool(args.baseline):
        parser.error("Supply both --combined and --baseline")
    compare(args.out, args.reference)
    if args.previous:
        compare_previous(args.out, args.previous)
    if args.combined:
        compare_combined(args.out, args.combined, args.baseline)
