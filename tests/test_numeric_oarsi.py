import unittest

import numpy as np

from kneeoa.numerics.oarsi import JOINT, summarize


class JointTests(unittest.TestCase):
    def test_mask_excludes_only_missing_grades_and_retains_zeros(self):
        truth = {"jsnl": np.array([0, 1, 2, 3, -999])}
        fit = {("jsnl", m.key): np.array([0, 1, 2, 3, 2]) for m in JOINT}
        rows, counts = summarize("oai", truth, [fit]*5)
        self.assertEqual([r["n"] for r in rows], [4]*5)
        self.assertEqual([r["qwk"] for r in rows], [100.]*5)
        self.assertEqual(counts[0]["pooled_count"], 5)
        self.assertEqual(sum(r["pooled_count"] for r in counts), 20)
