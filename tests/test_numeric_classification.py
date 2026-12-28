from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from kneeoa.numerics.archives import MODELS, prediction, load
from kneeoa.numerics.bundle import Bundle
from kneeoa.numerics.kl import scores


class ArchiveTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len({m.key for m in MODELS}), 14)
        self.assertEqual(sum(len(m.parameters) == 1 for m in MODELS), 9)
        self.assertEqual(sum(m.joint for m in MODELS), 5)
        self.assertEqual(MODELS[-1].specification()["Parameters"], 3*251358)
        self.assertEqual(MODELS[-1].specification()["Input_KiB"], 41.)

    def test_archive_alignment(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "one.npz"
            out = Bundle(root, "alignment")
            np.savez(p, ids=["b", "a"], true_kl=[2, 1])
            z = load(p, "one", out, ["a", "b"])
            np.testing.assert_array_equal(z["true_kl"], [1, 2])
            with self.assertRaises(ValueError):
                load(p, "one", out, ["a", "c"])
            np.savez(p, ids=["a", "a"])
            with self.assertRaises(ValueError):
                load(p, "two", out)

    def test_drift(self):
        data = dict(true_kl=[1], pred_kl=np.array([1]), prob_kl=np.eye(5)[[0]])
        with self.assertRaises(ValueError):
            prediction(data, "kl", [1])

    def test_agreement_formula(self):
        y = np.array([0, 0, 1, 2, 3])
        p = np.array([1, 0, 1, 3, 3])
        s = scores(np.bincount(4*y+p, minlength=16).reshape(4, 4))
        self.assertAlmostEqual(s["qwk"], 100*cohen_kappa_score(y, p, weights="quadratic"))
        self.assertAlmostEqual(s["f1"], 100*f1_score(y, p, average="weighted"))
        self.assertAlmostEqual(s["observed_mse"], .4)
