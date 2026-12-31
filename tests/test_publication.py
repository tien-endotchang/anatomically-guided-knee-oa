"""Small data-free checks for the current author assets."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from kneeoa.numerics.bundle import Bundle
from kneeoa.numerics.quantus import summarize
from kneeoa.numerics.reference import INVENTORY, compare_rows
from kneeoa.publication.diagrams import parts
from kneeoa.publication.drawing import register
from kneeoa.publication.examples import grid41
from kneeoa.publication.matrices import Matrices, check_cells
from kneeoa.publication.release import STAGES, TABLES, confirm, expected, inventory, statistics
from kneeoa.publication.tables import LAYOUT, TOKEN, display, interval_side, render
from kneeoa.publication.values import METHODS, METRICS, interval, one, quantus, score


class QuantusCells(unittest.TestCase):
    @staticmethod
    def rows(gaps=(0, 0, 0)):
        # One participant per grade at KL 2–4. Opposite contrasts also catch
        # accidental swaps between the two columns in Table S5.
        scores = np.full((5, 5, len(METHODS), len(METRICS)), 0.5)
        faith = scores[2:, :, :, METRICS.index("faithfulness")]
        faith[:, :, METHODS.index("KL-only")] -= np.asarray(gaps)[:, None]
        faith[:, :, METHODS.index("Tiulpin 2018")] += np.asarray(gaps)[:, None]
        summary, folds, pairs = summarize(
            scores, {"grade": np.arange(5), "person": np.array([0, 0, 1, 2, 3])}
        )
        return {
            "quantus_summary": summary,
            "quantus_contrasts": pairs,
            "quantus_folds": [dict(r, fold=str(r["fold"])) for r in folds],
            "quantus_validity": [
                dict(metric="per_fit", index=str(i), value=5) for i in range(5)
            ],
        }

    @staticmethod
    def cells(rows):
        values = {"oai/Knees": 5, "oai/Participants": 4}
        quantus(rows, values)
        return values

    def test_kl_2_4_faithfulness_preserves_each_bootstrap_interval(self):
        for gaps in ((1, 2, 3), (-3, -2, -1), (-1, 0, 1), (0, 1, 2), (-2, -1, 0)):
            with self.subTest(gaps=gaps):
                rows = self.rows(np.array(gaps) / 8)
                values = self.cells(rows)
                for model, sign in (("KL-only", 1), ("Tiulpin 2018", -1)):
                    ci = values[f"2-4/faithfulness/vs{model}"]
                    expected = sign * np.asarray(gaps) / 8
                    self.assertEqual(ci["low"], expected.min())
                    self.assertEqual(ci["high"], expected.max())
                    self.assertEqual(ci["delta"], expected.mean())

    def test_incomplete_bootstrap_and_wrong_difference_are_rejected(self):
        rows = self.rows()
        pair = one(
            rows["quantus_contrasts"], group="2-4", metric="faithfulness",
            model_a="Joint", model_b="KL-only",
        )
        pair["finite_draws"] = 9999
        with self.assertRaisesRegex(ValueError, "Incomplete Quantus bootstrap"):
            self.cells(rows)
        pair.update(finite_draws=10000, delta=0.1)
        with self.assertRaisesRegex(ValueError, "Wrong Quantus contrast"):
            self.cells(rows)

    def test_five_fit_counts_require_the_same_support_across_methods(self):
        rows = self.rows()
        rows["quantus_folds"][0]["n"] -= 1
        with self.assertRaisesRegex(ValueError, "Different valid knees"):
            self.cells(rows)

    def test_reference_catches_drift_even_when_both_intervals_include_zero(self):
        rows = self.rows((-0.125, 0, 0.125))
        key = "2-4/faithfulness/vsKL-only"
        original = self.cells(rows)[key]
        pair = one(
            rows["quantus_contrasts"], group="2-4", metric="faithfulness",
            model_a="Joint", model_b="KL-only",
        )
        pair["high"] += 0.00001
        changed = self.cells(rows)[key]
        self.assertEqual(display("metricCI", original), display("metricCI", changed))
        with self.assertRaisesRegex(ValueError, "Numeric mismatch"):
            compare_rows([changed], [original])


class Cells(unittest.TestCase):
    def test_non_finite_estimates_and_bounds_are_rejected(self):
        for field in ("delta", "low", "high"):
            for bad in ("nan", "-inf", "inf"):
                with self.subTest(field=field, value=bad):
                    row = {"delta": 0, "low": -1, "high": 1}
                    row[field] = bad
                    with self.assertRaisesRegex(ValueError, "Non-finite"):
                        interval(row)

    def test_best_is_selected_before_rounding(self):
        a, b = ({"v": x, "sd": "0.004"} for x in ("0.17011", "0.17010"))
        low = score(b, [a, b], "v", "sd", higher=False)
        high = score(a, [a, b], "v", "sd", higher=False)
        self.assertEqual(display("metric", low), r"\textbf{0.170}\,$\pm$\,0.004")
        self.assertEqual(display("metric", high), r"0.170\,$\pm$\,0.004")

    def test_ci_touching_zero(self):
        for lo, hi, label in [
            (0, 1, "incl.~0"),
            (-1, 0, "incl.~0"),
            (-1, 1, "incl.~0"),
            (1e-7, 1, "$>0$"),
            (-1, -1e-7, "$<0$"),
        ]:
            self.assertEqual(interval_side({"low": lo, "high": hi}), label)
        with self.assertRaises(ValueError):
            interval({"low": 1, "high": 0, "delta": 0})

    def test_duplicate_or_missing_key_rejected(self):
        row = {"model": "Joint"}
        for batch in ([], [row, row]):
            with self.assertRaises(ValueError):
                one(batch, model="Joint")

    def test_layout_uses_named_results(self):
        self.assertEqual(
            {p.name for p in LAYOUT.glob("*.tex")}, {f"Table_{n}.tex" for n in TABLES}
        )
        for p in LAYOUT.glob("*.tex"):
            s = p.read_text()
            self.assertGreater(len(TOKEN.findall(s)), 0)
            self.assertNotIn(r"\StudyCell", TOKEN.sub("", s))
        iv = (LAYOUT / "Table_IV.tex").read_text()
        self.assertEqual(iv.count("{side}"), 16)
        self.assertNotIn("common", iv)
        self.assertNotIn("2-4/", (LAYOUT / "Table_V.tex").read_text())
        self.assertEqual((LAYOUT / "Table_S5c.tex").read_text().count("/valid/"), 10)

    def test_custom_layout_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "Table_I.tex").write_text(r"n = \StudyCell{n}{demo}")
            render({"demo": 1000}, path / "ok", path)
            self.assertEqual((path / "ok/Table_I.tex").read_text(), "n = 1,000")
            with self.assertRaises(FileExistsError):
                render({"demo": 10}, path / "ok", path)
            with self.assertRaises(KeyError):
                render({}, path / "missing", path)
            with self.assertRaises(ValueError):
                render({"demo": 10, "stale": 1}, path / "extra", path)


def matrix():
    return [
        {
            "true": i,
            "predicted": j,
            "pooled_count": 5 * int(i == j),
            "fraction": float(i == j),
        }
        for i in range(4)
        for j in range(4)
    ]


class Art(unittest.TestCase):
    def test_grid_reflection(self):
        points = np.zeros((74, 2))
        points[63, 0] = 8
        right = grid41(points, False)
        left = grid41(points, True)
        self.assertEqual(len(np.unique(right, axis=0)), 41)
        np.testing.assert_allclose(left, right * [1, -1])
        self.assertEqual(len(right[abs(right[:, 1]) == 2]), 14)

    def test_matrix_order_and_counts(self):
        check_cells(matrix(), "true", "predicted", 4)
        for key in ("fraction", "pooled_count", "predicted"):
            batch = matrix()
            batch[0][key] = 2
            with self.assertRaises(ValueError):
                check_cells(batch, "true", "predicted", 4)

    def test_vector_matrix_with_default_fonts(self):
        with TemporaryDirectory() as tmp:
            register()
            out = Path(tmp)
            plot = Matrices(out)
            plot.oarsi = [row | {"panel": "JSNL"} for row in matrix()]
            plot.matrices(5, "oai", ["JSNL"], 1)
            self.assertTrue((out / "Figure_5.pdf").read_bytes().startswith(b"%PDF"))

    def test_smoothed_whole_knee_and_native_patches(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "parts"
            gray = np.zeros((561, 826), dtype=np.uint8)
            a = {
                "bg5": gray,
                "bf_gray": gray, "bf_joint": gray + 20, "bf_points": np.zeros((74, 2)),
                "raw": gray,
                "cam5_1": gray + 123,
                "patches": np.zeros((41, 16, 16), dtype=np.uint8),
                "raw1": np.full((41, 16, 16), 0.25, dtype=np.float32),
                "indices": np.arange(41),
                "points": np.zeros((74, 2)),
            }
            parts(a, dest)
            with Image.open(dest / "joint_smoothed.png") as im:
                np.testing.assert_array_equal(np.array(im), a["cam5_1"])
            with Image.open(dest / "maps/01.png") as im:
                self.assertEqual(im.size, (16, 16))
                self.assertEqual(im.getpixel((0, 0)), 16384)
            with (dest / "landmarks.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 41)


class PublicationChecks(unittest.TestCase):
    def test_refit_statistics_cannot_certify_the_paper_reference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = json.loads(INVENTORY.read_text())["artifacts"]
            for stage in STAGES:
                bundle = Bundle(root, stage)
                bundle.settings.update(refit={"kl": "new", "kl_oarsi": "new"}, draws=10000)
                for name, item in artifacts.items():
                    if item["stage"] == stage:
                        bundle.write(Path(name).stem, [{"value": 0}])
                if stage == "cohort":
                    bundle.track("oarsi", root / "oarsi/oarsi_classification.csv")
                bundle.finish(None)
            self.assertEqual(set(statistics(root)), set(STAGES))
            with self.assertRaisesRegex(ValueError, "Refits cannot certify"):
                statistics(root, reference=root / "reference")

    def test_complete_inventory(self):
        files = expected("all", False)
        self.assertEqual(len([p for p in files if p.startswith("figures/")]), 14)
        self.assertEqual(expected("all", True) - files, {"figures/Figure_4_all.pdf"})
        self.assertEqual(len(expected("matrices", False)), 4)
        self.assertFalse(
            any(p.startswith("figure1/") for p in expected("tables", False))
        )

    def test_modified_or_missing_artifact(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in expected("matrices", False):
                p = root / name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(b"test")
            data = {
                "artifacts": inventory(root, "matrices", False),
                "action": "matrices",
                "extra": False,
            }
            (root / "manifest.json").write_text(json.dumps(data))
            self.assertEqual(confirm(root), data)
            p.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "Modified"):
                confirm(root)
            p.unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                confirm(root)
