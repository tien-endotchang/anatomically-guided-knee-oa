import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader

from kneeoa.methods.ours.dataset import KneeMILDataset, mil_collate_fn
from kneeoa.methods.ours.inference_k_fold import most_ids, predict
from kneeoa.methods.ours.losses import CrossEntropy_MultiTask
from kneeoa.methods.ours.model import HEADS, build_model
from kneeoa.methods.ours.myutils import create_transforms
from kneeoa.methods.ours.preprocessing.patch_extraction import (
    PATCH_POINT_INDICES, create_patches_for_knee,
)
from kneeoa.methods.ours.train import run_epoch, targets_for, training_weights


def pil_augment(patch, mean, std):
    """The original per-patch transform, kept here as the reference."""
    img = Image.fromarray((patch * 255).astype(np.uint8))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(.7, 1.3))
    gamma = random.random()*2.5 + .5
    img = np.uint8((np.array(img).astype(np.float64)/255.)**gamma*255)
    return (torch.from_numpy(img).float().div(255) - mean) / std


def forward_per_knee(model, bags):
    """The original forward pass, one knee at a time."""
    features = [model.aggregator(model.patch_feature_extractor(bag))[1] for bag in bags]
    if hasattr(model, 'classifier'):
        return {'kl': torch.cat([model.classifier(f) for f in features])}
    return dict(zip(HEADS, map(torch.cat, zip(*[model.oai_heads(f) for f in features]))))


class OursTests(unittest.TestCase):
    def test_per_knee_momentum(self):
        for task in ('kl', 'kl_oarsi'):
            layers = [layer for layer in build_model(task).modules()
                      if isinstance(layer, torch.nn.BatchNorm2d)]
            self.assertTrue(layers)
            self.assertTrue(all(layer.momentum == 0.01 for layer in layers))

    def test_augmentation_matches_pil(self):
        patches = np.random.default_rng(0).random((400, 16, 16), dtype=np.float32)
        patches *= np.linspace(0, 1, 400, dtype=np.float32)[:, None, None]
        mean, std = torch.tensor(.4), torch.tensor(.2)
        transform, _ = create_transforms(np.array([.4]), np.array([.2]))
        random.seed(1)
        expected = torch.stack([pil_augment(p, mean, std) for p in patches])
        random.seed(1)
        actual = transform(torch.from_numpy(patches)[:, None])[:, 0]
        levels = ((actual - expected) * std * 255).abs().round()
        self.assertLessEqual(levels.max().item(), 1)  # CPU-dependent PIL rounding
        self.assertLess((levels > 0).float().mean().item(), 1e-4)

    def test_batched_forward_matches_per_knee(self):
        torch.manual_seed(0)
        bags = [torch.randn(41, 1, 16, 16, dtype=torch.float64)*(i+1) + i for i in range(5)]
        for task in ('kl', 'kl_oarsi'):
            for training in (True, False):
                old = build_model(task).double().train(training)
                for module in old.modules():
                    if isinstance(module, torch.nn.Dropout):
                        module.p = 0.
                new = copy.deepcopy(old)
                a, b = forward_per_knee(old, bags), new(bags)[0]
                b = b if isinstance(b, dict) else {'kl': b}
                for out in (a, b):
                    sum((v**2).sum() for v in out.values()).backward()
                for name in a:
                    torch.testing.assert_close(a[name], b[name])
                for p, q in zip(old.parameters(), new.parameters()):
                    torch.testing.assert_close(p.grad, q.grad)
                for p, q in zip(old.buffers(), new.buffers()):
                    torch.testing.assert_close(p, q)

    def test_patch_order_and_flip(self):
        image = np.arange(64*64, dtype=float).reshape(64, 64)
        args = (image, [(32, 32)]*74, PATCH_POINT_INDICES, 8, (16, 16))
        right, indices = create_patches_for_knee(*args)
        left, _ = create_patches_for_knee(*args, horizontally_flip=True)
        self.assertEqual(indices, [*range(9, 27), *range(44, 67)])
        np.testing.assert_array_equal(left, np.flip(right, axis=2))

    def test_missing(self):
        aux = torch.tensor([[[0, 2, -999, 2, 3, 1]]])
        with self.assertRaises(ValueError):
            targets_for(torch.tensor([1]), aux, 'zero')
        targets = targets_for(torch.tensor([1]), aux, 'mask')
        self.assertEqual(targets['osfm'].item(), -999)
        self.assertEqual(targets['jsnm'].item(), 0)
        self.assertEqual(targets['ostl'].item(), 3)
        self.assertEqual(targets['osfl'].item(), 1)
        logits = {name: torch.zeros(1, count) for name, count in HEADS.items()}
        loss, parts = CrossEntropy_MultiTask()(logits, targets)
        self.assertNotIn('osfm', parts)
        self.assertIn('jsnm', parts)
        self.assertAlmostEqual(loss.item(), (np.log(5)+.5*(len(parts)-1)*np.log(4))/len(parts), places=6)
        for weight in (1., .2):  # loss-weight ablation
            loss, _ = CrossEntropy_MultiTask(oarsi_weight=weight)(logits, targets)
            self.assertAlmostEqual(loss.item(), (np.log(5)+weight*(len(parts)-1)*np.log(4))/len(parts), places=6)

    def test_joint_selection(self):
        import json
        from kneeoa.methods.ours.train_k_fold import save_best_model
        from kneeoa.methods.ours.model import checkpoint_selection, validation_qwk
        from kneeoa.methods.ours.inference_k_fold import load_fold
        self.assertEqual(checkpoint_selection('kl'), 'kl')
        self.assertEqual(checkpoint_selection('kl_oarsi'), 'avg')
        with self.assertRaises(ValueError):
            validation_qwk('kl_oarsi', {'kl': {'kappa': .8}})
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            model = build_model('kl_oarsi')
            best = -np.inf
            for epoch, kl, other in [(1, .9, .4), (2, .8, .7), (3, .95, .5), (4, .8, .7)]:
                metrics = {k: {'kappa': kl if k == 'kl' else other} for k in HEADS}
                best = save_best_model(model, 'kl_oarsi', metrics, best, directory, 0, epoch, 'test')
            metadata = json.loads((directory/'best_model_avg_kappa_fold1.pth.json').read_text())
            self.assertEqual(metadata['epoch'], 2)
            self.assertAlmostEqual(metadata['validation_qwk'], (.8+6*.7)/7)
            self.assertFalse((directory/'best_model_kl_kappa_fold1.pth').exists())
            with self.assertRaises(ValueError):
                load_fold(directory, {}, 0, 'kl_oarsi', 'kl', 'cpu')

    def test_most_kl(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'most.h5'
            with h5py.File(path, 'w') as f:
                for name in ('subject_ids', 'image_ids', 'patch_point_indices'):
                    f[name] = []
                f['M0001_L/kl_grade'] = [2]
                f['M0001_R/kl_grade'] = [-999]
            self.assertEqual(most_ids(path), ['M0001_L'])

    def test_train_and_predict(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'toy.h5'
            ids = ['1_L', '2_R', '3_L']
            with h5py.File(path, 'w') as f:
                for i, key in enumerate(ids):
                    f[key+'/patches'] = np.full((41,16,16,1), 10000*(1+i), dtype=np.float32)
                    f[key+'/kl_grade'] = [i]
                    f[key+'/aux_feature'] = [[i, i, -999 if i == 2 else i, i, i, i]]
            transform, _ = create_transforms(np.array([.5]), np.array([.2]))
            for task in ('kl', 'kl_oarsi'):
                cfg = SimpleNamespace(task=task, H5_FILE=path, DEVICE='cpu', missing='mask',
                                      OARSI_TASKS=HEADS if task == 'kl_oarsi' else {'kl': 5})
                ds = KneeMILDataset(path, ids, task, transform)
                loader = DataLoader(ds, batch_size=3, collate_fn=mil_collate_fn)
                model = build_model(task)
                weights = training_weights(cfg, ids)
                criterion = (torch.nn.CrossEntropyLoss(weight=weights['kl']) if task == 'kl'
                             else CrossEntropy_MultiTask(weights))
                result = run_epoch(loader, model, criterion, torch.optim.Adam(model.parameters()),
                                   'cpu', True, cfg)
                self.assertEqual(result[-1], 3)
                rows, metrics = predict(model.eval(), loader, 'cpu', cfg.missing)
                self.assertEqual(rows['ids'].tolist(), ids)
                self.assertEqual(metrics['kl']['n'], 3)
                if task == 'kl_oarsi':
                    self.assertEqual(metrics['osfm']['n'], 2)
