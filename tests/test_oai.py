import json
import os
import unittest
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from kneeoa.data import cv_protocol as cv
from kneeoa.methods.ours.dataset import KneeMILDataset, mil_collate_fn
from kneeoa.methods.ours.model import build_model


# A partial or explicitly configured installation must fail if the files are missing.
private_split = unittest.skipUnless(
    bool(os.environ.get("KNEEOA_SPLIT_DIR")) or cv.SPLITS_PATH.exists() or cv.FOLDS_PATH.exists(),
    "Optional private QC v2 split is absent",
)


class ProtocolTests(unittest.TestCase):
    @private_split
    def test_portable_split_index(self):
        import csv
        from kneeoa.data.generate_cv_folds import INDEX, expand_index
        frozen = cv.load_protocol()
        with INDEX.open(newline='') as stream:
            assignments = list(csv.DictReader(stream))
        # Excluded grades play no role in the study.
        rows = sorted(frozen['ordered_eligible'] + [[k, 0] for k in frozen['excluded_ids']])
        reference, portable = expand_index(rows, assignments)
        self.assertEqual(reference, json.loads(cv.SPLITS_PATH.read_text()))
        self.assertEqual(portable, frozen)
        self.assertEqual(cv.digest(portable), cv.PORTABLE_SHA256)
        assignments[0]['validation_fold'] = 'exclude'
        with self.assertRaises(ValueError):
            expand_index(rows, assignments)

    @private_split
    def test_fixed_membership(self):
        p = cv.load_protocol()
        self.assertEqual(len(p['pool_ids']), 7150)
        self.assertEqual(len(p['test_ids']), 1794)
        self.assertEqual(len(p['excluded_ids']), 9)
        self.assertTrue(set(p['excluded_ids']).isdisjoint(p['pool_ids']))
        seen = []
        for number in range(1, 6):
            train, val, test = cv.fold_ids(p, number)
            self.assertEqual(list(test), p['test_ids'])
            self.assertEqual(len(train) + len(val), 7150)
            seen.extend(val)
        self.assertCountEqual(seen, p['pool_ids'])
        with self.assertRaises(ValueError):
            cv.fold_ids(p, 0)

    @private_split
    def test_landmark_qc(self):
        p = cv.load_protocol()
        ref = json.loads(cv.SPLITS_PATH.read_text())
        self.assertEqual(p['version'], 2)
        self.assertEqual(len({k[:-2] for k in p['pool_ids']}), 3602)
        self.assertEqual(len({k[:-2] for k in p['test_ids']}), 902)
        self.assertEqual([len(f['val']) for f in p['folds']], [1425, 1431, 1432, 1431, 1431])
        for part in ('train', 'val', 'test'):
            self.assertTrue(set(p['excluded_ids']).isdisjoint(ref[part]))
        self.assertEqual(sum(k[:-2] in {g[:-2] for g in p['pool_ids']}
                             for k in p['excluded_ids']), 5)
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp)/'cv_folds.json'
            old.write_text(json.dumps(dict(p, version=1)))
            with self.assertRaisesRegex(ValueError, 'different folds'):
                cv.load_protocol(old)

    @private_split
    def test_changed_fold_order_rejected(self):
        p = cv.load_protocol()
        p['folds'][0]['train'].reverse()
        with self.assertRaisesRegex(ValueError, 'digest'):
            cv.validate_protocol(p, json.loads(cv.SPLITS_PATH.read_text()))

    @private_split
    def test_label_change_rejected(self):
        p = cv.load_protocol()
        groups, grades = zip(*p['ordered_eligible'])
        with self.assertRaises(ValueError):
            cv.validate_reference_rows(p, groups, [(grades[0]+1)%5, *grades[1:]])

    def test_ours_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'toy.h5'
            with h5py.File(path, 'w') as h:
                k = h.create_group('123_L')
                k['patches'] = np.ones((41, 16, 16, 1), dtype=np.uint16)
                k['kl_grade'] = [2]
            for task in ('kl', 'kl_oarsi'):
                ds = KneeMILDataset(path, ['123_L'], task)
                if task == 'kl_oarsi':
                    with self.assertRaises(KeyError):
                        ds[0]
                    with h5py.File(path, 'a') as h:
                        h['123_L/aux_feature'] = [[1, 0, -999, 2, 3, 0]]
                x, y, ids, aux = mil_collate_fn([ds[0]])
                self.assertEqual(ids, ['123_L'])
                self.assertEqual(y.tolist(), [2])
                with torch.no_grad():
                    logits = build_model(task).eval()(x)[0]
                if task == 'kl':
                    self.assertIsNone(aux)
                    self.assertEqual(logits.shape, (1, 5))
                else:
                    self.assertEqual(aux[0, 0, 2].item(), -999)
                    self.assertEqual(list(logits), 'kl jsnm jsnl osfm ostm ostl osfl'.split())
