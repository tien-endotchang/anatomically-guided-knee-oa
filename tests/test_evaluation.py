import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kneeoa.evaluation.classification import compare, evaluate, score, summarize
from kneeoa.evaluation.cohorts import HEADS, REFERENCE, fingerprint
from kneeoa.evaluation.predictions import read_fold


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        ids = np.array([f'{i}_L' for i in range(5)])
        self.rows = {'ids': ids}
        labels = {}
        for head in HEADS:
            n = 5 if head == 'kl' else 4
            y = np.arange(5) if n == 5 else np.array([0, 1, 2, 3, -999])
            p = np.eye(n)[np.arange(5) % n]
            self.rows.update({f'true_{head}': y, f'prob_{head}': p, f'pred_{head}': p.argmax(1)})
            labels[head] = fingerprint(ids, y)
        self.reference = patch.dict(REFERENCE, oai=labels)
        self.reference.start()
        self.addCleanup(self.reference.stop)

    def test_fixed_cohort_permutation_and_mask(self):
        for fold in range(1, 6):
            with self.assertRaisesRegex(ValueError, 'exactly folds'):
                evaluate(self.root, 'oai', 'kl_oarsi', False)
            np.savez(self.root / f'test_pred_fold{fold}.npz',
                     **{k: np.roll(v, fold, axis=0) for k, v in self.rows.items()})
        report = evaluate(self.root, 'oai', 'kl_oarsi', False)
        self.assertEqual(report['folds'][0]['jsnl']['n'], 4)
        self.assertEqual(report['summary']['kl']['kappa'], {'mean': 1, 'std': 0})
        np.testing.assert_array_equal(report['confusion'], np.eye(5))

    def test_old_training_cohort_rejected_even_without_metric_comparison(self):
        for fold in range(1, 6):
            np.savez(self.root / f'test_pred_fold{fold}.npz', **self.rows)
        (self.root/'metrics.json').write_text(
            '{"dataset":"oai","task":"kl_oarsi","protocol_sha256":"legacy"}')
        with self.assertRaisesRegex(ValueError, 'split mismatch'):
            evaluate(self.root, 'oai', 'kl_oarsi', False)

    def test_corruption(self):
        path = self.root / 'fold.npz'
        for key, value in [('ids', '1_L'), ('ids', '9_R'), ('true_kl', 1), ('pred_kl', 1),
                           ('prob_kl', np.nan), ('prob_kl', .7), ('true_jsnl', -999)]:
            with self.subTest(key=key, value=value):
                bad = self.rows[key].copy()
                bad[0] = value
                np.savez(path, **{**self.rows, key: bad})
                with self.assertRaises(ValueError):
                    read_fold(path, 'oai', 'kl_oarsi')

    def test_metrics_and_reference_mismatch(self):
        scores = score([0, 0, 1, 2], [0, 0, 2, 1])
        self.assertAlmostEqual(scores['f1'], .5)
        self.assertAlmostEqual(scores['kappa'], 7 / 11)
        folds = [{'kl': dict(scores, acc=x)} for x in [0, 0, .5, 1, 1]]
        self.assertAlmostEqual(summarize(folds)['kl']['acc']['std'], np.sqrt(.2))
        with self.assertRaises(ValueError):
            compare(folds, folds[::-1])


class RunnerTests(unittest.TestCase):
    def test_method_commands(self):
        import os
        import subprocess
        from kneeoa.config import ROOT

        def commands(*args):
            # Echo Python arguments so this test never starts a training run.
            return subprocess.check_output(
                ['bash', ROOT / 'scripts/methods/ours.sh', *args],
                env={**os.environ, 'PY': '/bin/echo', 'DEVICE': 'cpu'}, text=True)

        full = commands('all')
        self.assertEqual(full.count('ours.train_k_fold'), 2)
        self.assertEqual(full.count('-m kneeoa.methods.ours.inference_k_fold'), 4)
        self.assertEqual(full.count('--num_epochs 200'), 2)
        self.assertIn('check_oai --task kl_oarsi', full)
        most = commands('test-most', 'kl')
        self.assertNotIn('train_k_fold', most)
        self.assertNotIn('check_oai', most)
        self.assertIn('inference_k_fold --task kl --dataset most --device cpu', most)


class DistributionTests(unittest.TestCase):
    def test_table_i_counts_each_participant_once_per_cohort(self):
        import csv
        import tempfile
        from pathlib import Path
        from kneeoa.evaluation.cohorts import participant_count
        from kneeoa.reporting.distribution import COHORTS, save_table
        self.assertEqual(participant_count(['100_L', '100_R', '200_R']), 2)
        with self.assertRaises(ValueError):
            participant_count(['100'])
        rows = [[key, 3, head, 2, 0, 0, 0, 0 if head == 'kl' else 'NA', 1]
                for key in COHORTS for head in HEADS]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'table'
            save_table(rows, out, dict.fromkeys(COHORTS, 2))
            with (out/'table_i.csv').open() as stream:
                data = list(csv.DictReader(stream))
            self.assertEqual(len(data), 18)
            self.assertEqual(data[0]['Participants'], '2')
            self.assertEqual(data[0]['Knees'], '3')
            self.assertEqual(sum(r['Grade'] == 'Missing' for r in data), 3)
            self.assertEqual((out/'table_i.tex').read_text().count('2 participants'), 3)
            self.assertTrue((out/'table_i.pdf').is_file())
            with self.assertRaises(ValueError):
                save_table(rows, out, dict.fromkeys(COHORTS, 1))

    def test_table_i_order_and_missing(self):
        from kneeoa.reporting.distribution import paper_rows
        rows = [[split, 10, head, i, 0, 0, 0, 0 if head == 'kl' else 'NA', 10 - i]
                for split in ('oai_dev', 'oai', 'most') for i, head in enumerate(HEADS)]
        table = list(paper_rows(rows))
        self.assertEqual(len(table), 18)
        self.assertEqual(table[0], ['Train/Val (OAI)', 10, 0, 0, 6, 3, 5, 4, 2, 1])
        self.assertEqual(table[-1], ['Test (MOST)', 10, 'Missing', 10, 4, 7, 5, 6, 8, 9])
        rows[0][-1] = 1
        with self.assertRaises(ValueError):
            list(paper_rows(rows))
