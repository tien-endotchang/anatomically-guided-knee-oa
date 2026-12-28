import unittest

import torch
import torch.nn.functional as F

from kneeoa.explainability.cam import explain, knee_scale, predict_logits
from kneeoa.methods.ours.model import BagBatchNorm2d, build_model, set_eval_bn


class TestMILAttribution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 41, 1, 16, 16)

    def test_scaling(self):
        raw = torch.zeros(2, 41, 16, 16)
        raw[0, :2] = torch.tensor([1., 10.])[:, None, None]
        out = knee_scale(raw)
        torch.testing.assert_close(out[0], raw[0]/10)
        self.assertFalse(out[1].any())
        raw[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            knee_scale(raw)

    def test_direct_backward(self):
        for task in ('kl', 'kl_oarsi'):
            net = set_eval_bn(build_model(task).eval(), 'per_knee')
            with torch.no_grad():
                result = explain(net, self.x, [4, 0], return_details=True)
            torch.testing.assert_close(result['logits'], predict_logits(net, self.x))
            self.assertTrue(all(p.grad is None for p in net.parameters()))
            # Single knee, explicit convolutional blocks and ordinary backward.
            for j, target in enumerate((4, 0)):
                ext = net.patch_feature_extractor
                for bn in ext.modules():
                    if isinstance(bn, BagBatchNorm2d):
                        bn.n_bags = 1
                a = ext.conv_block3[:2](ext.conv_block2(ext.conv_block1(self.x[j])))
                a.retain_grad()
                h = ext.fc(ext.conv_block3[2:](a).flatten(1))
                _, pooled = net.aggregator(h[None])
                head = net.classifier if task == 'kl' else net.oai_heads.head_0
                head(pooled)[0, target].backward()
                cam = (a.grad * a).sum(1).relu()
                expected = F.interpolate(cam[None], scale_factor=4, mode='bilinear',
                                         align_corners=False)[0]
                torch.testing.assert_close(result['raw'][j], expected, atol=1e-7, rtol=1e-4)
            torch.testing.assert_close(result['maps'], knee_scale(result['raw']))

    def test_targets_and_order(self):
        net = build_model('kl_oarsi').eval()
        d = explain(net, self.x, return_details=True)
        torch.testing.assert_close(d['targets'], d['logits'].argmax(1))
        rev = explain(net, self.x.flip(1), d['targets'])
        torch.testing.assert_close(rev.flip(1), d['maps'], atol=2e-6, rtol=1e-4)
        with self.assertRaises(ValueError):
            explain(net, self.x, [0, 5])
        self.assertFalse(net.patch_feature_extractor.conv_block3[1]._forward_hooks)
        with self.assertRaises(ValueError):
            explain(net.train(), self.x)
