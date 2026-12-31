"""Synthetic checks for the additional MOST landmark analysis."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from kneeoa.numerics.most_overlap import rescore, screening


def points(root, person, subject, left, right):
    folder = root / person / subject / "PA10"
    folder.mkdir(parents=True)
    for side, bounds in zip("LR", (left, right), strict=True):
        xy = np.column_stack([np.linspace(*bounds, 74), np.arange(74)])
        np.savetxt(folder / f"test_{side}.pts", xy, header="{", footer="}", comments="")


class OverlapTests(unittest.TestCase):
    def test_bilateral_ranges_and_preprocessed_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            points(directory, "M0001", "a", (10, 20), (0, 9))
            points(directory, "M0002", "b", (9, 20), (0, 10))
            points(directory, "M0003", "c", (0, 9), (10, 20))
            points(directory, "M0004", "d", (1, 10), (1, 10))
            records = dict.fromkeys("abcd", "test")
            group = {"M0001", "M0002", "M0003"}
            flagged, digest = screening(directory, records, group)
            self.assertEqual(flagged, {"M0002"})
            self.assertEqual(digest, screening(directory, records, reversed(sorted(group)))[1])
            with self.assertRaises(ValueError):
                screening(directory, records, group | {"M0005"})
            points(directory, "M0002_alt", "b", (9, 20), (0, 10))
            with self.assertRaises(ValueError):
                screening(directory, records, group)

    def test_fold_average_feature_mask_and_unrounded_difference(self):
        y = np.array([0, 1, 2, 3, 1, -999, 0])
        omit = np.array([True, False, False, False, False, True, False])
        predictions = [np.array([j % 4, 0, 2, 2, 1, 3, j % 2]) for j in range(5)]
        result = rescore(y, predictions, omit, 4)

        def expected(mask):
            return np.mean([100 * cohen_kappa_score(
                y[mask], p[mask], labels=list(range(4)), weights="quadratic"
            ) for p in predictions])

        self.assertEqual((result["knees"], result["excluded"]), (6, 1))
        before = expected(y >= 0)
        after = expected((y >= 0) & ~omit)
        self.assertAlmostEqual(result["original_qwk"], before)
        self.assertAlmostEqual(result["restricted_qwk"], after)
        self.assertAlmostEqual(result["delta"], after - before)
        self.assertEqual(y[5], -999)
        self.assertTrue(omit[5])

    def test_invalid_inputs_fail_closed(self):
        y = np.arange(5)
        keep = np.zeros(5, dtype=bool)
        self.assertEqual(rescore(y, [y] * 5, keep, 5)["original_qwk"], 100)
        for preds, mask in (([y] * 4, keep), ([y] * 5, ~keep), ([y + 1] * 5, keep),
                            ([y] * 5, keep[1:]), ([y] * 5, y), ([y.astype(float)] * 5, keep)):
            with self.subTest(preds=len(preds), mask=mask), self.assertRaises(ValueError):
                rescore(y, preds, mask, 5)
