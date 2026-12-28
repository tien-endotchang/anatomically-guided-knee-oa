import unittest

import numpy as np

from kneeoa.explainability.geometry import project_branches, paired_roi
from kneeoa.explainability.anatomy import native_scores
from kneeoa.methods.tiulpin2018.gradcam import roi_heatmap, source_heatmap


class TestProjection(unittest.TestCase):
    def test_crop_and_reflection(self):
        rng = np.random.default_rng(28)
        maps = rng.random((5,2,10,10))
        maps[0,0] = 0
        maps[1] = 0
        for flipped in (False, True):
            row = dict(image_shape=[256,301],box_xyxy=[-52,-42,340,350],
                       pad_ltrb=[52,42,39,94],flipped=flipped)
            y, x, v = project_branches(maps, row)
            mask = source_heatmap(np.ones((2, 10, 10)), row) > 0
            np.testing.assert_array_equal(np.nonzero(mask), (y, x))
            for m, values in zip(maps, v.T, strict=True):
                np.testing.assert_array_equal(paired_roi(m), roi_heatmap(m))
                expected = source_heatmap(m, row)
                if expected.max():
                    expected /= expected.max()
                np.testing.assert_allclose(values, expected[y, x], atol=1e-7)

    def test_native_coverage_includes_zeros(self):
        med = np.array([True, True, False, False])
        a = np.array([True, True, True, False])
        b = np.array([False, True, True, True])
        o = np.repeat([[1.], [0.], [.4]], 10, axis=1)
        t = np.repeat([[1.], [.3], [.9]], 5, axis=1)
        grid = (None, None, None, None, med, np.tile([med, ~med], (3, 1)), a, b, o, t)
        scores = native_scores(grid)
        np.testing.assert_allclose(scores[:2, :, 0], [[.5, .5, 1.], [.4, .4, .6]])
