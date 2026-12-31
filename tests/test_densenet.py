"""Offline invariants for the DenseNet-DRS baselines. No patient data or downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import models

from kneeoa.data.cv_protocol import digest, fold_ids
from kneeoa.methods.densenet_drs import custom_models
from kneeoa.methods.densenet_drs.dataset import Knees, fold_datasets, test_dataset
from kneeoa.methods.densenet_drs.preprocessing import checksum, validate
from kneeoa.methods.densenet_drs.roi import FEMUR, PLATEAU, ROI_SIZE, check_roi, extract
from kneeoa.methods.densenet_drs.inference_k_fold import load_checkpoint, predict, result_hashes, verified_complete
from kneeoa.methods.densenet_drs.train import MODELS, STUDY, file_hash, fit, fold_complete, model_key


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


def write_cache(root, labels, *, sample=False, flipped=False):
    (root / 'roi').mkdir(parents=True)
    rows = {}
    rng = np.random.default_rng(0)
    for key, kl in labels.items():
        roi = rng.integers(0, 256, (ROI_SIZE, ROI_SIZE), dtype=np.uint8)
        cv2.imwrite(str(root / 'roi' / f'{key}.png'), roi)
        rows[key] = dict(kl=kl, plateau_indices=list(PLATEAU), femur_indices=list(FEMUR),
                         flipped=flipped, roi_size=ROI_SIZE, roi_sha256=checksum(roi))
    (root / 'manifest.json').write_text(json.dumps(rows))
    (root / 'summary.json').write_text(json.dumps(
        dict(dataset='oai', sample=sample, manifest_sha256=digest(rows))))
    return rows


class Roi(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(4096, size=(700, 800)).astype(float)

    def test_size_and_no_flip(self):
        left, row = extract(self.image, landmarks(), [0.2, 0.2], 'L')
        right, _ = extract(self.image, landmarks(), [0.2, 0.2], 'R')
        self.assertEqual((left.shape, left.dtype), ((ROI_SIZE, ROI_SIZE), np.uint8))
        np.testing.assert_array_equal(left, right)
        self.assertFalse(row['flipped'])

    def test_marker_stays_on_its_side(self):
        image = self.image.copy()
        image[270:290, 600:620] = 1e5  # right of the joint centre in the radiograph
        roi, _ = extract(image, landmarks(), [0.2, 0.2], 'L')
        _, xs = np.where(roi == roi.max())
        self.assertGreater(xs.mean(), ROI_SIZE / 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            check_roi(np.zeros((ROI_SIZE, ROI_SIZE), np.uint8))
        with self.assertRaises(ValueError):
            check_roi(np.ones((310, 310), np.uint8))
        flat = landmarks()
        flat[list(PLATEAU)] = flat[PLATEAU[0]]
        with self.assertRaisesRegex(ValueError, 'Degenerate'):
            extract(self.image, flat, [0.2, 0.2], 'L')


class Cache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.protocol = fake_protocol()
        self.labels = dict(self.protocol['ordered_eligible'])

    def test_validate_and_corruption(self):
        rows = write_cache(self.root / 'c', self.labels)
        validate(self.root / 'c', 'oai', self.labels)
        key = next(iter(rows))
        cv2.imwrite(str(self.root / 'c' / 'roi' / f'{key}.png'), np.full((ROI_SIZE, ROI_SIZE), 7, np.uint8))
        with self.assertRaises(ValueError):
            validate(self.root / 'c', 'oai', self.labels)

    def test_flipped_or_wrong_labels_rejected(self):
        write_cache(self.root / 'f', self.labels, flipped=True)
        with self.assertRaisesRegex(ValueError, 'unflipped'):
            validate(self.root / 'f', 'oai', self.labels)
        write_cache(self.root / 'g', self.labels)
        wrong = dict(self.labels, **{next(iter(self.labels)): 4})
        with self.assertRaisesRegex(ValueError, 'KL'):
            validate(self.root / 'g', 'oai', wrong)

    def test_folds_and_test_set(self):
        write_cache(self.root / 'c', self.labels)
        train, val = fold_datasets(self.root / 'c', 2, self.protocol)
        fold = self.protocol['folds'][1]
        self.assertEqual((list(train.keys), list(val.keys)), (fold['train'], fold['val']))
        x, y = val[0]
        self.assertEqual(tuple(x.shape), (3, ROI_SIZE, ROI_SIZE))
        test = test_dataset(self.root / 'c', 'oai', self.protocol)
        x, y, key = test[0]
        self.assertEqual(key, self.protocol['test_ids'][0])
        self.assertEqual(int(y), self.labels[key])

    def test_cache_must_match_protocol(self):
        partial = dict(list(self.labels.items())[:-1])
        write_cache(self.root / 'full', partial)
        with self.assertRaisesRegex(ValueError, 'differ'):
            fold_datasets(self.root / 'full', 1, self.protocol)
        write_cache(self.root / 'sample', partial, sample=True)
        train, val = fold_datasets(self.root / 'sample', 1, self.protocol)
        self.assertTrue(set(train.keys) | set(val.keys) <= set(partial))

    def test_missing_and_duplicate_ids(self):
        write_cache(self.root / 'c', self.labels)
        key = next(iter(self.labels))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            Knees(self.root / 'c', [key, key], self.labels)
        (self.root / 'c' / 'roi' / f'{key}.png').unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            Knees(self.root / 'c', [key], self.labels)


class Training(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.protocol = fake_protocol()
        write_cache(self.root / 'roi', dict(self.protocol['ordered_eligible']))
        self.cfg = dict(STUDY, epochs=2, batch_size=4)
        self.train = self.root / 'runs' / 'antonycnn' / 'kl' / 'train'
        for fold in (1, 2):
            identity = dict(model='antonycnn', fold=fold, config=self.cfg, roi='roi',
                            protocol_sha256=digest(self.protocol))
            train, val, _ = fold_ids(self.protocol, fold)
            identity.update(train_ids_sha256=digest(list(train)), val_ids_sha256=digest(list(val)))
            fit(self.root / 'roi', self.protocol, fold, identity, self.train / f'fold{fold}', 0, torch.device('cpu'))

    def test_outputs_and_no_overwrite(self):
        path = self.train / 'fold1'
        for name in ('settings.json', 'history.jsonl', 'best.pt', 'complete.json'):
            self.assertTrue((path / name).is_file(), name)
        history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
        self.assertEqual([h['epoch'] for h in history], [1, 2])
        self.assertEqual(set(history[0]['validation']), {'n', 'acc', 'f1', 'kappa'})
        identity = json.loads((path / 'settings.json').read_text())
        with self.assertRaises(FileExistsError):
            fit(self.root / 'roi', self.protocol, 1, identity, path, 0, torch.device('cpu'))

    def test_skip_complete_fold(self):
        identity = dict(model='antonycnn', fold=1, config=self.cfg, roi='roi',
                        protocol_sha256=digest(self.protocol))
        self.assertFalse(fold_complete(self.train / 'fold3', identity))
        self.assertTrue(fold_complete(self.train / 'fold1', identity))
        with self.assertRaises(FileExistsError):   # different settings
            fold_complete(self.train / 'fold1', dict(identity, config=dict(self.cfg, epochs=3)))
        (self.train / 'fold2' / 'complete.json').unlink()
        with self.assertRaisesRegex(FileExistsError, 'Incomplete'):   # unfinished fold
            fold_complete(self.train / 'fold2', dict(identity, fold=2))

    def test_checkpoint_checks(self):
        net, record = load_checkpoint(self.train, 'antonycnn', 1, self.protocol, 'cpu')
        self.assertEqual(record['fold'], 1)
        with self.assertRaisesRegex(ValueError, 'seed'):
            load_checkpoint(self.train, 'antonycnn', 1, self.protocol, 'cpu', seed=21)
        with self.assertRaisesRegex(ValueError, 'another model'):
            load_checkpoint(self.train, 'densenet121', 1, self.protocol, 'cpu')
        (self.train / 'fold2').rename(self.root / 'tmp')
        (self.train / 'fold1').rename(self.train / 'fold2')
        with self.assertRaisesRegex(ValueError, 'fold'):
            load_checkpoint(self.train, 'antonycnn', 2, self.protocol, 'cpu')
        with open(self.train / 'fold2' / 'best.pt', 'ab') as f:
            f.write(b'0')
        with self.assertRaisesRegex(ValueError, 'changed'):
            load_checkpoint(self.train, 'antonycnn', 2, self.protocol, 'cpu')
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.train, 'antonycnn', 3, self.protocol, 'cpu')

    def test_ensemble_sums_logits(self):
        nets = [load_checkpoint(self.train, 'antonycnn', f, self.protocol, 'cpu')[0] for f in (1, 2)]
        data = test_dataset(self.root / 'roi', 'oai', self.protocol)
        loader = DataLoader(data, batch_size=1)
        rows = predict(nets, loader, 'cpu')
        x = torch.stack([data[i][0] for i in range(len(data))])
        with torch.inference_mode():
            expected = torch.softmax(nets[0](x) + nets[1](x), 1).numpy()
        np.testing.assert_allclose(rows['prob_kl'], expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(rows['ids'], self.protocol['test_ids'])
        np.testing.assert_allclose(rows['prob_kl'].sum(1), 1, atol=1e-5)
        np.testing.assert_array_equal(rows['pred_kl'], rows['prob_kl'].argmax(1))


class Inference(unittest.TestCase):
    def test_densenet_offline_single_and_drs(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        protocol = fake_protocol()
        train, val, _ = fold_ids(protocol, 1)
        key = "densenet121"
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        # Exercise the training constructor without fetching the ImageNet file.
        with patch.object(models, "densenet121", wraps=models.densenet121) as build, patch.object(
            type(weights), "get_state_dict", return_value=models.densenet121(weights=None).state_dict()
        ):
            reference = MODELS[key]().eval()
            build.assert_called_with(weights=weights)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            type(weights), "get_state_dict", side_effect=AssertionError("ImageNet access at inference")
        ) as download:
            root = Path(tmp)
            path = root / "fold1"
            path.mkdir()
            images = torch.randn(2, 3, ROI_SIZE, ROI_SIZE)
            batch = [(images, torch.tensor([1, 2]), protocol["test_ids"])]
            nets, logits = [], []

            def save(seed, state):
                torch.save(dict(model=key, fold=1, protocol_sha256=digest(protocol),
                                train_ids_sha256=digest(list(train)), val_ids_sha256=digest(list(val)),
                                config=dict(seed=seed), selection=dict(epoch=1, validation={}),
                                state_dict=state), path / "best.pt")
                (path / "complete.json").write_text(json.dumps(dict(sha256=file_hash(path / "best.pt"))))

            for seed in (42, 21, 84):
                # Distinct classifier parameters and batch normalization buffers per member.
                with torch.no_grad():
                    reference.classifier.bias[0] = seed / 10
                    reference.features.norm0.running_mean.fill_(seed / 100)
                save(seed, reference.state_dict())
                net, record = load_checkpoint(root, key, 1, protocol, "cpu", seed)
                self.assertEqual(record["seed"], seed)
                self.assertFalse(net.training)
                with torch.inference_mode():
                    logits.append(reference(images))
                    torch.testing.assert_close(net(images), logits[-1], rtol=0, atol=0)
                nets.append(net)
            for count in (1, 3):
                scores = predict(nets[:count], batch, "cpu")
                expected = torch.softmax(sum(logits[:count]), 1).numpy()
                np.testing.assert_array_equal(scores["prob_kl"], expected)
                np.testing.assert_array_equal(scores["pred_kl"], expected.argmax(1))

            partial = reference.state_dict()
            del partial["classifier.bias"]
            save(42, partial)
            with self.assertRaisesRegex(RuntimeError, "classifier.bias"):
                load_checkpoint(root, key, 1, protocol, "cpu")
            download.assert_not_called()

    def test_skip_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'oai'
            inputs = dict(dataset='oai', model='antonycnn', checkpoints={'antonycnn/fold1': 'a'})
            self.assertFalse(verified_complete(out, inputs, [1]))
            out.mkdir()
            (out / 'metrics.json').write_text('{}')
            np.savez_compressed(out / 'test_pred_fold1.npz', ids=np.array(['x']))
            with self.assertRaisesRegex(FileExistsError, 'Incomplete'):   # no marker
                verified_complete(out, inputs, [1])
            (out / 'completed.json').write_text(json.dumps(dict(inputs=inputs, files=result_hashes(out, [1]))))
            self.assertTrue(verified_complete(out, inputs, [1]))
            with self.assertRaises(FileExistsError):   # new checkpoint
                verified_complete(out, dict(inputs, checkpoints={'antonycnn/fold1': 'b'}), [1])
            (out / 'metrics.json').write_text('{"changed": 1}')
            with self.assertRaises(FileExistsError):   # edited result
                verified_complete(out, inputs, [1])


class Misc(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(model_key('densenet121', 42), 'densenet121')
        self.assertEqual(model_key('densenet121', 84), 'densenet121_seed84')

    def test_antony_output(self):
        with torch.inference_mode():
            out = custom_models.AntonyCnn().eval()(torch.zeros(2, 3, ROI_SIZE, ROI_SIZE))
        self.assertEqual(tuple(out.shape), (2, 5))


if __name__ == '__main__':
    unittest.main()
