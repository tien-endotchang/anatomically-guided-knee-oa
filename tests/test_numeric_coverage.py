import unittest

import numpy as np

from kneeoa.numerics.coverage import intersect


class CoverageTests(unittest.TestCase):
    @staticmethod
    def sample():
        # Only the middle three pixels are shared. First and last pixels have native peaks.
        a = np.array([1, 1, 1, 1, 0], dtype=bool)
        b = a[::-1]
        medial = np.array([1, 1, 1, 0, 0], dtype=bool)
        mil = np.tile(np.array([1., .2, .0, .4])[:, None], (1, 10))
        ti = np.tile(np.array([.1, .3, .0, 1.])[:, None], (1, 5))
        return (None, None, None, None, medial, medial[None], a, b, mil, ti)

    def test_keeps_native_scale_and_zero_pixels(self):
        values, counts = intersect(self.sample())
        np.testing.assert_allclose(values[:2], [[.1, .1, .2], [.4, .4, 0.]])
        np.testing.assert_array_equal(counts[0], [4, 4, 3])

    def test_reject_empty_region(self):
        project = self.sample()
        project[5][:] = False
        with self.assertRaises(ValueError):
            intersect(project)
