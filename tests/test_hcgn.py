"""Offline invariants for the HCGN baseline. No patient data or downloads."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.data.cv_protocol import digest
from kneeoa.methods.hcgn.dataset import fold_datasets, test_dataset
from kneeoa.methods.hcgn.inference_k_fold import load_checkpoint, predict, result_hashes, verified_complete
from kneeoa.methods.hcgn.preprocessing import checksum, validate
from kneeoa.methods.hcgn.roi import FEMUR, PLATEAU, ROI_SIZE, extract
from kneeoa.methods.hcgn.train import ARCH, STUDY, build_model
from kneeoa.methods.hcgn.train_k_fold import fit, fold_complete


def landmarks():
    pts = np.zeros((74, 2))
    pts[list(PLATEAU)] = [[230, 300], [570, 300]]
    pts[list(FEMUR)] = [[245, 260], [575, 260]]
    return pts


def fake_protocol(n=12):
    """Six patients in train/val, one in test, labels cycle through KL 0-4."""
    ids = [f'90000{p:02d}_{s}' for p in range(n // 2 + 1) for s in 'LR']
    labels = {k: i % 5 for i, k in enumerate(ids)}
    pool, test = ids[:n], ids[n:]
    folds = []
    for f in range(5):
        val = [k for k in pool if int(k[5:7]) % 5 == f]
        folds.append(dict(fold=f, train=[k for k in pool if k not in val], val=val))
    return dict(ordered_eligible=[[k, labels[k]] for k in ids], pool_ids=pool,
                test_ids=test, folds=folds)


def write_cache(root, labels, *, size=ROI_SIZE):
    (root / 'roi').mkdir(parents=True)
    rows = {}
    rng = np.random.default_rng(0)
    for key, kl in labels.items():
        roi = rng.integers(0, 256, (size, size), dtype=np.uint8)
        cv2.imwrite(str(root / 'roi' / f'{key}.png'), roi)
        rows[key] = dict(kl=kl, plateau_indices=list(PLATEAU), femur_indices=list(FEMUR),
                         flipped=False, roi_size=size, roi_sha256=checksum(roi))
    (root / 'manifest.json').write_text(json.dumps(rows))
    (root / 'summary.json').write_text(json.dumps(
        dict(dataset='oai', sample=False, manifest_sha256=digest(rows))))
    return rows


class Data(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.protocol = fake_protocol()
        self.labels = dict(self.protocol['ordered_eligible'])

    def test_roi_is_384_and_unflipped(self):
        image = np.random.default_rng(42).integers(4096, size=(700, 800)).astype(float)
        roi, row = extract(image, landmarks(), [0.2, 0.2], 'L')
        self.assertEqual((ROI_SIZE, roi.shape, roi.dtype), (384, (384, 384), np.uint8))
        self.assertFalse(row['flipped'])

    def test_224_cache_rejected(self):
        write_cache(self.root / 'old', self.labels, size=224)
        with self.assertRaises(ValueError):
            validate(self.root / 'old', 'oai', self.labels)

    def test_folds_and_test_set(self):
        write_cache(self.root / 'c', self.labels)
        validate(self.root / 'c', 'oai', self.labels)
        train, val = fold_datasets(self.root / 'c', 2, self.protocol)
        fold = self.protocol['folds'][1]
        self.assertEqual((list(train.keys), list(val.keys)), (fold['train'], fold['val']))
        x, _ = train[0]
        self.assertEqual(tuple(x.shape), (3, ROI_SIZE, ROI_SIZE))
        x, y, key = test_dataset(self.root / 'c', 'oai', self.protocol)[0]
        self.assertEqual(key, self.protocol['test_ids'][0])
        self.assertEqual(int(y), self.labels[key])


class Model(unittest.TestCase):
    def test_output_and_parameter_groups(self):
        torch.manual_seed(0)
        net = build_model(pretrained=False).eval()
        with torch.inference_mode():
            out = net(torch.zeros(2, 3, ROI_SIZE, ROI_SIZE))
        self.assertEqual(tuple(out.shape), (2, 5))
        self.assertEqual((ARCH['k'], ARCH['heads']), (1, 1))
        self.assertGreater(sum(p.numel() for p in net.backbone.parameters()), 2.7e7)

    def test_gat_with_k1_attends_only_to_itself(self):
        """Documents the authors' graph: with k=1 the KNN edges are all self-loops."""
        torch.manual_seed(0)
        layer = build_model(pretrained=False).gnn_layer1.eval()
        x = torch.randn(2, 96, 8, 8)
        nodes = x.reshape(2, 96, -1).transpose(1, 2).reshape(-1, 96)
        with torch.inference_mode():
            knn = layer.conv1(nodes, layer.edge_index(x.reshape(2, 64, 96)))
            self_only = layer.conv1(nodes, torch.empty(2, 0, dtype=torch.long))
        torch.testing.assert_close(knn, self_only)


class Training(unittest.TestCase):
    """Two folds, two epochs, 12 synthetic knees, random weights, on CPU."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.protocol = fake_protocol()
        write_cache(cls.root / 'roi', dict(cls.protocol['ordered_eligible']))
        cls.cfg = dict(STUDY, epochs=2, batch_size=4)
        cls.train = cls.root / 'runs' / 'hcgn' / 'kl' / 'train'
        for fold in (1, 2):
            fit(cls.root / 'roi', cls.protocol, fold, cls.identity(fold), cls.train / f'fold{fold}',
                0, torch.device('cpu'), pretrained=False)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def identity(cls, fold):
        return dict(model='hcgn', arch=ARCH, fold=fold, config=cls.cfg, roi='roi',
                    protocol_sha256=digest(cls.protocol))

    def test_outputs(self):
        path = self.train / 'fold1'
        for name in ('settings.json', 'history.jsonl', 'best.pt', 'complete.json'):
            self.assertTrue((path / name).is_file(), name)
        history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
        self.assertEqual([h['epoch'] for h in history], [1, 2])
        self.assertEqual(history[0]['lr'], [STUDY['cnn_lr'], STUDY['lr']])
        self.assertEqual(set(history[0]['validation']), {'n', 'acc', 'f1', 'kappa'})
        self.assertGreaterEqual(history[0]['seconds'], 0)
        self.assertGreaterEqual(json.loads((path / 'complete.json').read_text())['seconds'], 0)
        with self.assertRaises(FileExistsError):
            fit(self.root / 'roi', self.protocol, 1, self.identity(1), path, 0, torch.device('cpu'),
                pretrained=False)

    def test_skip_complete_fold(self):
        self.assertFalse(fold_complete(self.train / 'fold3', self.identity(1)))
        self.assertTrue(fold_complete(self.train / 'fold1', self.identity(1)))
        with self.assertRaises(FileExistsError):   # different settings
            fold_complete(self.train / 'fold1', dict(self.identity(1), config=dict(self.cfg, epochs=3)))

    def test_checkpoint_and_predictions(self):
        net, record = load_checkpoint(self.train, 1, self.protocol, 'cpu')
        self.assertEqual(record['fold'], 1)
        with self.assertRaisesRegex(ValueError, 'fold'):
            load_checkpoint(self.train, 1, dict(self.protocol, test_ids=[]), 'cpu')
        data = test_dataset(self.root / 'roi', 'oai', self.protocol)
        rows = predict(net, DataLoader(data, batch_size=1), 'cpu')
        np.testing.assert_array_equal(rows['ids'], self.protocol['test_ids'])
        np.testing.assert_allclose(rows['prob_kl'].sum(1), 1, atol=1e-5)
        np.testing.assert_array_equal(rows['pred_kl'], rows['prob_kl'].argmax(1))


class Inference(unittest.TestCase):
    def test_skip_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'oai'
            inputs = dict(dataset='oai', model='hcgn', checkpoints={'fold1': 'a'})
            self.assertFalse(verified_complete(out, inputs, [1]))
            out.mkdir()
            (out / 'metrics.json').write_text('{}')
            np.savez_compressed(out / 'test_pred_fold1.npz', ids=np.array(['x']))
            with self.assertRaisesRegex(FileExistsError, 'Incomplete'):   # no marker
                verified_complete(out, inputs, [1])
            (out / 'completed.json').write_text(json.dumps(dict(inputs=inputs, files=result_hashes(out, [1]))))
            self.assertTrue(verified_complete(out, inputs, [1]))
            with self.assertRaises(FileExistsError):   # new checkpoint
                verified_complete(out, dict(inputs, checkpoints={'fold1': 'b'}), [1])


if __name__ == '__main__':
    unittest.main()
