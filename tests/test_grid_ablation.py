import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from kneeoa.evaluation.grid_ablation import joint_draws, load_inputs
from kneeoa.reporting.grid_ablation import main_table


class TestGridReport(unittest.TestCase):
    def test_shared_draws_mask_each_feature_and_keep_both_knees(self):
        rng = np.random.default_rng(18)
        people = np.repeat(np.arange(30), 2)
        y = rng.integers(4, size=60)
        y[::5] = -999
        predictions = rng.integers(4, size=(10, 60))
        scores = joint_draws(people, [(y, predictions), (y, predictions)], 12, 81)
        np.testing.assert_array_equal(scores[:, 0], scores[:, 1])
        reference = []
        for subjects in np.random.default_rng(81).integers(30, size=(12, 30)):
            idx = np.stack([2*subjects, 2*subjects+1], axis=1).ravel()
            idx = idx[y[idx] != -999]
            values = [cohen_kappa_score(y[idx], p[idx], weights='quadratic') for p in predictions]
            reference.append(np.reshape(values, (2, 5)).mean(1))
        np.testing.assert_allclose(scores[:, 0], reference, atol=1e-12)

    def test_wrong_archive_fails_before_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root/'P0_kl_s42/attempt_01/ours/kl/train'
            folder.mkdir(parents=True)
            (folder/'completed.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                load_inputs(root, {'ours/kl': root}, {})

    def test_equal_feature_weights_and_no_kl_in_macro(self):
        rows = []
        for i in range(8):
            row = dict(task='kl' if i == 0 else 'kl_oarsi')
            for group in ('grid', 'anatomical'):
                for metric in ('acc', 'f1', 'kappa'):
                    row[f'{group}_{metric}_mean'] = 90 if i < 2 else 10*i
            rows.append(row)
        table = main_table(rows)
        self.assertEqual(table.count('45.00'), 2)
        self.assertEqual(table.count('---'), 2)
