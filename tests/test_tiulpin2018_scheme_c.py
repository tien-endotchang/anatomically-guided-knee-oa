import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from kneeoa.methods.tiulpin2018.experiment import SMOKE, STUDY
from kneeoa.methods.tiulpin2018.model import KneeNet
from kneeoa.methods.tiulpin2018.scheme_c import SEEDS, combine, paired_batch, train_fold


class SchemeCTests(unittest.TestCase):
    def test_seed_set_and_logits(self):
        self.assertEqual(SEEDS, (21, 42, 84))
        self.assertEqual(5 * len(SEEDS) * STUDY['epochs'] * STUDY['batches'], 750000)
        with self.assertRaises(ValueError):
            combine({42: torch.zeros(1, 5)})
        z = torch.tensor([[[0., 1.], [1., 0.], [0., 2.]]])
        scores = combine(dict(zip(SEEDS, z.unbind(1))))
        torch.testing.assert_close(scores['single'], z[:, 1])
        torch.testing.assert_close(scores['ensemble'], z.sum(1))
        self.assertFalse(torch.allclose(scores['ensemble'].softmax(1), z.softmax(2).mean(1)))

    def test_different_targets_and_independent_feature_maps(self):
        models = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = KneeNet().eval()
            with torch.no_grad():
                model.classifier.weight.uniform_(-.01, .015)
                model.classifier.bias[1 if seed == 42 else 3] += 100
            models[seed] = model
        x = torch.randn(3, 2, 128, 128)
        logits, heat = paired_batch(models, x)
        with torch.no_grad():
            expected = []
            for i, model in enumerate(models.values()):
                z, features = model(x, return_maps=True)
                torch.testing.assert_close(logits[:, i], z)
                def reference(c):
                    w = model.classifier.weight[c].view(2, 256, 1, 1)
                    return (torch.stack(features, dim=1)*w).sum(2).relu()/100
                expected.append(reference(3))
                if i == 1:
                    torch.testing.assert_close(heat['single'], reference(1))
            torch.testing.assert_close(heat['ensemble'], sum(expected)/3)
        self.assertTrue(all(p.grad is None for m in models.values() for p in m.parameters()))

    def test_verified_seed_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'roi').mkdir()
            labels = {str(i): i % 5 for i in range(10)}
            rng = np.random.default_rng(1)
            for k in labels:
                cv2.imwrite(str(path/'roi'/f'{k}.png'), rng.integers(65536, size=(350,350), dtype=np.uint16))
            args = (path/'fold', path, labels, list(labels)[:5], list(labels)[5:],
                    dict(fold=1, protocol_sha256='test'), SMOKE, 0, 'cpu')
            _, stats, sha = train_fold(*args)
            with patch('kneeoa.methods.tiulpin2018.scheme_c.fit', side_effect=AssertionError):
                _, same, hashes = train_fold(*args)
                self.assertEqual((same, hashes), (stats, sha))
            (path/'fold/seed84/best.pt').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'changed weights'):
                train_fold(*args)
