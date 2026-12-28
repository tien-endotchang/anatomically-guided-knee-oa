import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from kneeoa.methods.tiulpin2018.dataset import bootstrap, LimitedSampler, statistics
from kneeoa.methods.tiulpin2018.experiment import fit, restore, SMOKE, STUDY
from kneeoa.methods.tiulpin2018.model import KneeNet


class ExperimentTests(unittest.TestCase):
    def test_shared_bn_and_maps(self):
        model = KneeNet()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 595077)
        pair = torch.randn(2, 2, 128, 128)
        with torch.no_grad():
            model(pair)
            self.assertEqual(model.branch[1].num_batches_tracked.item(), 2)
            model.eval()
            logits, maps = model(pair, return_maps=True)
            for m in maps:
                self.assertEqual(m.shape, (2, 256, 10, 10))
            pooled = torch.cat([m.mean((2, 3)) for m in maps], 1)
            torch.testing.assert_close(logits, model.classifier(pooled))
            torch.testing.assert_close(logits, model(pair))

    def test_schedule(self):
        labels = {str(i): i % 5 for i in range(5726)}
        pool = bootstrap(list(labels), labels, STUDY['bootstrap'], 42)
        self.assertEqual(Counter(labels[k] for k in pool), dict.fromkeys(range(5), 17175))
        sampler = LimitedSampler(len(pool), STUDY['batches'] * STUDY['batch_size'])
        self.assertEqual(len(set(sampler)), 32000)
        self.assertEqual(STUDY['epochs'] * STUDY['batches'], 50000)
        with self.assertRaises(ValueError):
            LimitedSampler(3, 4)

    def test_stats_first_patch_only(self):
        x = torch.tensor([[[[0., 1.]], [[9., 9.]]]])
        np.testing.assert_allclose(statistics([(x, None)]), [.5, .5**.5])

    def test_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'roi').mkdir()
            labels = {str(i): i % 5 for i in range(10)}
            rng = np.random.default_rng(7)
            for key in labels:
                image = rng.integers(0, 65536, (350, 350), dtype=np.uint16)
                cv2.imwrite(str(root/'roi'/f'{key}.png'), image)
            dest = root/'fold'
            identity = dict(config=SMOKE, fold=3, protocol_sha256='test', oai_manifest='sample')
            fit(root, labels, list(labels)[:5], list(labels)[5:], dest, identity, 0, 'cpu')
            _, stats, _ = restore(dest, identity, 'cpu')
            self.assertGreater(stats[1], 0)
            for change in (dict(fold=1), dict(config=STUDY), dict(oai_manifest='other')):
                with self.assertRaises(ValueError):
                    restore(dest, identity | change, 'cpu')
            (dest/'best.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                restore(dest, identity, 'cpu')
