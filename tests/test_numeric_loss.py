import unittest

from kneeoa.evaluation.cohorts import HEADS
from kneeoa.numerics.loss import average


class WeightTests(unittest.TestCase):
    def test_seven_head_selection_weight(self):
        metrics = {h: {"kappa": 0. if h == "kl" else .7} for h in HEADS}
        self.assertAlmostEqual(average(metrics), .6)
        del metrics["kl"]
        with self.assertRaises(ValueError):
            average(metrics)
