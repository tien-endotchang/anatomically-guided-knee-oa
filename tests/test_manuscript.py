import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import cohen_kappa_score

from kneeoa.evaluation.cohorts import HEADS, REFERENCE, fingerprint
from kneeoa.evaluation.paired_qwk import bootstrap, paired_predictions
from kneeoa.reporting.paper_classification import FEATURES, MODELS, cells, counts, normalize


class ManuscriptTests(unittest.TestCase):
    def test_grade_counts_are_knees(self):
        from kneeoa.reporting.paper_classification import grade_labels
        matrix = np.array([[4, 6], [0, 0]])
        self.assertEqual(grade_labels(matrix), ['0 (n=2)', '1 (n=0)'])
        with self.assertRaises(ValueError):
            grade_labels(matrix + 1)

    def test_cluster_bootstrap_matches_direct_resampling(self):
        people = np.repeat(np.arange(4), 2)
        y = np.arange(8) % 5
        pred = np.random.default_rng(7).integers(0, 5, (10, len(y)))
        expected = []
        for draw in np.random.default_rng(3).integers(4, size=(12, 4)):
            ix = np.concatenate([np.flatnonzero(people == k) for k in draw])
            scores = [cohen_kappa_score(y[ix], p[ix], weights='quadratic', labels=range(5))
                      for p in pred]
            expected.append(np.mean(scores[5:])-np.mean(scores[:5]))
        np.testing.assert_allclose(bootstrap(people, y, pred, 12, 3),
                                   np.quantile(expected, [.025, .975]))

    def test_reordered_folds_and_bad_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in ('kl', 'kl_oarsi'):
                d = root/task/'oai'
                d.mkdir(parents=True)
                for i in range(1, 6):
                    path = d/f'test_pred_fold{i}.npz'
                    ix = np.roll(np.arange(3), i)
                    ids = np.array(['1_L', '1_R', '2_L'])
                    np.savez(path, ids=ids[ix], true_kl=ix, pred_kl=ix)
            people, y, pred = paired_predictions(root, 'oai')
            np.testing.assert_array_equal(people, ['1', '1', '2'])
            np.testing.assert_array_equal(pred, np.tile(y, (10, 1)))
            np.savez(path, ids=ids, true_kl=y+1, pred_kl=y)
            with self.assertRaises(ValueError):
                paired_predictions(root, 'oai')

    def test_feature_masks_and_empty_row(self):
        ids = np.array([f'{i}_L' for i in range(6)])
        fields = {'ids': ids}
        refs = {}
        for index, h in enumerate(HEADS):
            n = 5 if h == 'kl' else 4
            pred = np.arange(len(ids)) % n
            y = pred.copy()
            if h != 'kl':
                y[:index % 3] = -999
            fields.update({f'true_{h}': y, f'pred_{h}': pred, f'prob_{h}': np.eye(n)[pred]})
            refs[h] = fingerprint(ids, y)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(REFERENCE, oai=refs):
            for i in range(1, 6):
                np.savez(Path(tmp)/f'test_pred_fold{i}.npz', **fields)
            matrices = counts(Path(tmp), 'kl_oarsi', FEATURES)
            for h, matrix in matrices.items():
                self.assertEqual(matrix.sum(), 5*(6-HEADS.index(h)%3))
                np.testing.assert_allclose(normalize(matrix), np.eye(4))
        self.assertTrue(np.isnan(normalize(np.zeros((4, 4)))).all())

    def test_highlights_only_complete_comparisons(self):
        scores = dict.fromkeys(('acc', 'f1', 'kappa'), dict(mean=.751, std=.02))
        self.assertNotIn('textbf', list(cells([scores, None]))[0][2])
        for row in cells([scores, scores]):
            self.assertIn('textbf', row[2])
            self.assertNotIn('textbf', row[0])

    def test_baseline_members(self):
        from kneeoa.methods.hcgn.model_stats import INPUT, build_model
        from kneeoa.methods.densenet_drs.model_stats import BUILDERS, INPUT as roi
        for key, build, shape, members in [
                ('hcgn/kl', lambda: build_model(pretrained=False), INPUT, 1),
                ('densenet_drs/antonycnn/kl', BUILDERS['antonycnn'], roi, 1),
                ('densenet_drs/densenet121_drs/kl', BUILDERS['densenet121'], roi, 3)]:
            count = sum(p.numel() for p in build().parameters())
            self.assertEqual(MODELS[key][1:], ((count,) * members, shape))
        self.assertEqual(MODELS['tiulpin2018/kl'][1], (595077,) * 3)

    def test_table_ii_members_and_external_layout(self):
        from kneeoa.reporting.paper_classification import tables
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('tables', 'csv'):
                (root/name).mkdir()
            tables(root, {})
            oai, most = (root/'tables/Table_II.tex').read_text().split('MOST / External evaluation')
            self.assertEqual(oai.count('Members & Params/fold'), 2)
            self.assertIn('Tiulpin 2018 & 3 & 1,785,231', oai)
            self.assertIn('Tiulpin 2020 (Joint) & 2 & 51,668,762', oai)
            self.assertIn('Ours (KL) & 1 & 248,262', oai)
            self.assertIn(r'2$\times$128$\times$128 $\cdot$ 128.0', oai)
            rows = [s for s in most.splitlines() if s.startswith(r'\multicolumn{4}')]
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(s.count(' & ') == 3 for s in rows))
            self.assertNotIn('1,785,231', most)
            self.assertIn('tiulpin2018/kl,3,1785231,', (root/'csv/models.csv').read_text())

    def test_table_iii_uses_valid_knees_per_task(self):
        from kneeoa.reporting.paper_classification import ORDER, feature_sample_size
        a, b = ORDER[6:]
        reports = {key: {'oai': {'folds': [{'jsnl': {'n': 1794}, 'ostl': {'n': 1134}}
                                            for _ in range(5)]}} for key in (a, b)}
        self.assertEqual(feature_sample_size(reports, 'jsnl'), '1,794')
        self.assertEqual(feature_sample_size(reports, 'ostl'), '1,134')
        self.assertEqual(feature_sample_size({}, 'ostl'), '---')
        reports[b]['oai']['folds'][-1]['ostl']['n'] = 1794
        with self.assertRaisesRegex(ValueError, 'ostl'):
            feature_sample_size(reports, 'ostl')
        reports[b]['oai']['folds'].pop()
        with self.assertRaisesRegex(ValueError, 'five'):
            feature_sample_size(reports, 'jsnl')

    def test_architecture_sizes(self):
        from kneeoa.methods.ours.model import build_model
        from kneeoa.methods.tiulpin2018.model import KneeNet
        for key, model in [('tiulpin2018/kl', KneeNet()), ('ours/kl', build_model('kl')),
                           ('ours/kl_oarsi', build_model('kl_oarsi'))]:
            self.assertEqual(MODELS[key][1][0], sum(p.numel() for p in model.parameters()))
        self.assertEqual(sum(MODELS['tiulpin2020/kl_oarsi'][1]), 51668762)
