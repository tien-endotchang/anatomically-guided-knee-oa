import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from kneeoa.methods.tiulpin2018.gradcam import explain_fold, gradcam, roi_heatmap, source_heatmap
from kneeoa.methods.tiulpin2018.model import KneeNet


class GradCamTests(unittest.TestCase):
    def test_branch_weights_and_batch_independence(self):
        model = KneeNet().eval()
        pair = torch.randn(2, 2, 128, 128)
        logits, target, maps = gradcam(model, pair, [1, 4])
        with torch.no_grad():
            direct, features = model(pair, return_maps=True)
            torch.testing.assert_close(logits, direct)
            # GAP on 100 positions makes d logit/d activation exactly W/100.
            weights = model.classifier.weight[target].view(2, 2, 256, 1, 1)
            expected = (weights * torch.stack(features, dim=1)).sum(2).relu() / 100
            torch.testing.assert_close(maps, expected)
            single = gradcam(model, pair[1:], [4])[2]
            torch.testing.assert_close(maps[1:], single)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with self.assertRaises(ValueError):
            gradcam(model, pair, [5, 0])
        with self.assertRaises(ValueError):
            gradcam(model.train(), pair)

    def test_patch_orientation_and_relative_strength(self):
        maps = np.zeros((2, 10, 10), dtype=np.float32)
        self.assertFalse(roi_heatmap(maps).any())
        maps[:, 3, 2] = [1, 2]
        heat = roi_heatmap(maps)
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        self.assertAlmostEqual(y, 169, delta=2)
        self.assertAlmostEqual(x, 293, delta=2)
        self.assertAlmostEqual(heat[:, :153].max(), .5, places=5)
        self.assertFalse(heat[:, 153:197].any())
        self.assertFalse(heat[:125].any())
        self.assertFalse(heat[253:].any())
        maps[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            roi_heatmap(maps)

    def test_display_taper_is_optional_and_preserves_support(self):
        maps = np.ones((2, 10, 10), np.float32)
        original = maps.copy()
        row = dict(image_shape=[350, 350], box_xyxy=[0, 0, 350, 350],
                   pad_ltrb=[0]*4, flipped=True)
        raw = source_heatmap(maps, row)
        demo = source_heatmap(maps, row, edge_taper=True)
        np.testing.assert_array_equal(raw > 0, demo > 0)
        np.testing.assert_array_equal(demo, roi_heatmap(maps, edge_taper=True)[:, ::-1])
        self.assertEqual(raw.sum(), 2*128**2)
        self.assertLess(demo.sum(), raw.sum())
        self.assertEqual(demo[189, 89], 1)
        self.assertLess(demo[125, 25], 1)
        np.testing.assert_array_equal(maps, original)

    def test_original_frame_with_padding_and_flip(self):
        maps = np.zeros((2, 10, 10), dtype=np.float32)
        maps[0] = 1
        roi = roi_heatmap(maps)
        for flipped in (False, True):
            row = dict(image_shape=[300, 310], box_xyxy=[-30, -10, 320, 340],
                       pad_ltrb=[30, 10, 10, 40], flipped=flipped)
            source = source_heatmap(maps, row)
            expected = roi[:, ::-1] if flipped else roi
            np.testing.assert_array_equal(source, expected[10:310, 30:340])
        row['pad_ltrb'][0] = 0
        with self.assertRaises(ValueError):
            source_heatmap(maps, row)

    def test_wrong_prediction_rejected(self):
        model = KneeNet().eval()
        pair = torch.randn(1, 2, 128, 128)

        class Loader(list):
            dataset = SimpleNamespace(ids=['1_R'], labels={'1_R': 2})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.npz'
            np.savez(path, ids=['1_R'], true_kl=[2], prob_kl=np.zeros((1, 5)), pred_kl=[0])
            with self.assertRaisesRegex(ValueError, 'differs'):
                explain_fold(model, Loader([(pair, None)]), 'cpu', path, True)
