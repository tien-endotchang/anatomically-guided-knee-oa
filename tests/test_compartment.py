import unittest
import numpy as np
from kneeoa.explainability.geometry import medial_mask, outcomes


class CompartmentTests(unittest.TestCase):
    def test_slanted_boundary_and_ties(self):
        p = np.zeros((74, 2))
        p[55] = [2, 2]
        xy = np.array([0.5, 1.5, 1.5])
        y = np.array([1.5, 0.5, 1.5])
        for left in (True, False):
            np.testing.assert_array_equal(medial_mask(xy, y, p, left), [left, not left, not left])
        with self.assertRaises(ValueError):
            medial_mask(xy, y, -p, False)

    def test_f_outcome_specific(self):
        grades = np.array([[1,0,0,1,1,0], [0,0,0,1,0,0], [2,0,0,1,0,0], [1,0,-999,1,0,0]])
        jsn, os = outcomes(np.array([2,3,1,4]), grades)
        np.testing.assert_array_equal(jsn[2], [True,False,False,True])
        np.testing.assert_array_equal(os[2], [False,True,False,False])
