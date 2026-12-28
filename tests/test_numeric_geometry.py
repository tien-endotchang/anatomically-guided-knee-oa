import unittest

import numpy as np

from kneeoa.numerics.geometry import overlap


class PatchGeometryTests(unittest.TestCase):
    def test_union_denominator(self):
        self.assertAlmostEqual(overlap(np.array([[2, 2], [3, 2]]), 2, (8, 8)), 100/3)
        self.assertEqual(overlap(np.array([[2, 2]]*3), 2, (8, 8)), 100)
        with self.assertRaises(ValueError):
            overlap(np.array([[0, 0]]), 4, (8, 8))
