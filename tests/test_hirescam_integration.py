"""Build a combined proof using synthetic verified explanation assets."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kneeoa.explainability import release
from kneeoa.reporting import manuscript as paper


class CombinedReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = self.root / 'review.json'
        self.out = self.root / 'combined'
        self.maps = self.root / 'maps'
        models = {name: name for name in paper.ORDER}
        self.options = dict(models=models, oai='oai', most='most', hirescam='maps',
                            grid41='grid', most_oarsi=dict(table='table', ours='ours_most',
                                                         tiulpin2020='tiulpin_most'))
        for data in ('oai', 'most'):
            (self.root / data).write_text(data)
            for model in models:
                folder = self.root / model / data
                folder.mkdir(parents=True)
                for name in ['metrics.json', *(f'test_pred_fold{i}.npz' for i in range(1, 6))]:
                    (folder / name).write_text(name)
        for name in release.FILES:
            path = self.maps / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(name)
        self.info = dict(method=release.METHOD, metrics=release.METRICS,
                         protocol=release.PORTABLE_SHA256, target='clean_predicted_kl',
                         selection=release.SELECTION, coverage='native', display='B',
                         compiled=False, backend={}, clean_key='fixture',
                         h5_sha256=paper.sha(self.root/'oai'),
                         scheme_sha256=paper.sha(self.root/'tiulpin2018/kl/oai/metrics.json'),
                         artifacts=release.hashes(self.maps, release.FILES))

    def build(self):
        def fixture(rows, out, participants):
            out.mkdir()
            (out/'table_i.csv').touch()
            (out/'table_i.tex').touch()

        def grid(root, models, out, hashes):
            self.assertTrue((out/'supplementary/Table_S9.tex').exists())
            (out/'tables/Table_VI.tex').touch()
            return dict(verified=True)

        self.config.write_text(json.dumps(self.options))
        (self.maps/'manifest.json').write_text(json.dumps(self.info))
        with (patch.object(paper, 'verify_archive'), patch.object(paper, 'distribution', return_value=[]),
              patch.object(paper, 'save_table', side_effect=fixture),
              patch.object(paper, 'evaluate', return_value={}), patch.object(paper, 'tables'),
              patch.object(paper, 'figures'), patch.object(paper, 'compare', return_value=(
                  dict(dataset='oai', participants=2, mean_delta=0., ci_low=0., ci_high=0., p=None), [])),
              patch('kneeoa.reporting.most_assets.integrate', return_value=dict(verified=True)),
              patch('kneeoa.reporting.grid_ablation.build', side_effect=grid)):
            paper.build(self.config, self.out, 10, 123, False)

    def test_combined_review_preserves_classification_layout(self):
        self.build()
        text = (self.out/'Review.tex').read_text()
        self.assertNotIn('DeclareMathSizes', text)
        self.assertNotIn('Figure_S1', text)
        self.assertNotIn('pending', text)
        inputs = ['tables/Table_III', 'figures/Figure_5', 'tables/Table_IV', 'figures/Figure_6',
                  'figures/Figure_7', 'tables/Table_V', 'tables/Table_VI',
                  'supplementary/Supplement_tables', 'supplementary/Table_S10',
                  'supplementary/Table_S13']
        positions = [text.index('{' + s + '}') for s in inputs]
        self.assertEqual(positions, sorted(positions))
        meta = json.loads((self.out/'provenance.json').read_text())
        self.assertEqual(meta['pending'], [])
        self.assertEqual(meta['quantus']['metrics'], release.METRICS)
        for name in ('grid41', 'most_oarsi'):
            self.assertTrue(meta[name]['verified'])

    def test_reject_mixed_attributions(self):
        self.options['pre_bn'] = 'old'
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())

    def test_reject_other_scheme(self):
        self.info['scheme_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Scheme C'):
            self.build()

    def test_reject_changed_table(self):
        (self.maps/'tables/Table_IV.tex').write_text('modified')
        with self.assertRaisesRegex(ValueError, 'Modified'):
            self.build()

    def test_keep_outputs_separate(self):
        self.out = self.maps / 'combined'
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.build()
        self.assertFalse(self.out.exists())

    def test_grid_needs_verified_supplement(self):
        del self.options['hirescam']
        with self.assertRaisesRegex(ValueError, 'Grid41 requires'):
            self.build()
        self.assertFalse(self.out.exists())

    def test_classification_only(self):
        del self.options['hirescam'], self.options['grid41']
        self.build()
        text = (self.out/'Review.tex').read_text()
        self.assertIn('Figure_5', text)
        self.assertNotIn('Table_IV', text)
        self.assertNotIn('Figure_6', text)
        self.assertNotIn('Supplement_tables', text)
        self.assertTrue(text.endswith('\\end{document}\n'))

    def test_empty_attribution_path_is_an_error(self):
        self.options['hirescam'] = ''
        with self.assertRaisesRegex(ValueError, 'hirescam must'):
            self.build()
        self.assertFalse(self.out.exists())
