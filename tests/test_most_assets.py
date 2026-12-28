import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kneeoa.reporting import most_assets as assets


class MostAssetsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.out = base / 'paper'
        self.roots = {key: base / key for key in ('table', 'ours', 'tiulpin2020')}
        for path in [*self.roots.values(), *(self.out / k for k in ('csv', 'tables', 'statistics'))]:
            path.mkdir(parents=True)
        self.table = self.roots['table']
        self.oai = self.out / 'csv/Table_III.csv'
        self.oai.write_text('dataset,n\n' + 'oai,10\n' * 12)
        (self.out / 'tables/Table_III.tex').write_text('original')
        for name in assets.REPORT:
            (self.table / name).write_text(name)
        (self.table / 'Table_III.csv').write_text(self.oai.read_text() + 'most,20\n' * 12)
        (self.table / 'KL_replay.csv').write_text('strict_pass,changed\nFalse,3\n')
        self.hashes = {'grid41/test': 'retained'}
        runs = {}
        for key in assets.RUNS:
            root = self.roots[key]
            folds = []
            for i in range(1, 6):
                name = f'test_pred_fold{i}.npz'
                (root / name).write_bytes(bytes([i]))
                self.hashes[f'{key}/kl_oarsi/most/{name}'] = str(i)
                folds.append(dict(reference=str(i), prediction=assets.sha(root / name)))
            run = dict(h5='h5', protocol=assets.PORTABLE_SHA256, labels='labels', folds=folds)
            (root / 'run.json').write_text(json.dumps(run))
            runs[key] = assets.sha(root / 'run.json')
        files = {name: assets.sha(self.table / name) for name in assets.REPORT}
        self.enterContext(patch.object(assets, 'REPORT', files))
        self.enterContext(patch.object(assets, 'RUNS', runs))

    def integrate(self):
        return assets.integrate(self.roots, self.out, self.hashes, 'h5')

    def test_combined_table_and_both_sources(self):
        info = self.integrate()
        self.assertFalse(info['strict_kl_replay'])
        self.assertEqual(info['kl_changes'], 3)
        self.assertEqual(len(assets.rows(self.oai)), 24)
        self.assertEqual(len(assets.rows(self.out / 'csv/Table_III_OAI.csv')), 12)
        self.assertEqual((self.out / 'tables/Table_III_OAI.tex').read_text(), 'original')
        self.assertEqual(self.hashes['grid41/test'], 'retained')
        self.assertEqual(sum(k.startswith('most_oarsi/') for k in self.hashes), 19)
        self.assertEqual(len(list((self.out / 'statistics').iterdir())), 4)

    def test_reject_changed_panel_before_replacement(self):
        self.oai.write_text('dataset,n\noai,11\n')
        with self.assertRaisesRegex(ValueError, 'OAI panel'):
            self.integrate()
        self.assertFalse((self.out / 'csv/Table_III_OAI.csv').exists())

    def test_reject_changed_aggregate(self):
        (self.table / 'CPU_boundary.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'report file'):
            self.integrate()

    def test_reject_unreviewed_run(self):
        (self.roots['tiulpin2020'] / 'run.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'run'):
            self.integrate()

    def test_reject_changed_prediction(self):
        (self.roots['ours'] / 'test_pred_fold5.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'prediction'):
            self.integrate()

    def test_reject_changed_reference(self):
        self.hashes['tiulpin2020/kl_oarsi/most/test_pred_fold1.npz'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'KL reference'):
            self.integrate()
