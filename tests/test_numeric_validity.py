import unittest

import numpy as np

from kneeoa.numerics.quantus import validity


class ValidityTests(unittest.TestCase):
    def test_missing_score_is_paired_by_fit(self):
        z = np.ones((3, 5, 3, 4))
        z[0, 1, 2, 1] = z[0, 1, 0, 1] = np.nan
        z[1, :, 2, 1] = np.nan
        stats = validity(z, np.array([3, 4, 1]))
        self.assertEqual(stats["per_fit"], [2, 1, 2, 2, 2])
        self.assertEqual(stats["invalid"], 6)
        self.assertEqual(stats["unique_knees_with_data"], 2)
        self.assertEqual(stats["missing_by_KL"], [0, 0, 0, 1, 5])
        z[2, 0, 1, 3] = np.nan
        with self.assertRaises(ValueError):
            validity(z, np.array([3, 4, 1]))
