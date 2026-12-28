"""Regression tests for the private proof comparison, with generated fixtures only."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.evaluation import check_hirescam as audit


class ReplayChecks(unittest.TestCase):
    def test_detect_changed_figure_and_rounded_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            new, previous = root/'after', root/'before'
            for path in (new, previous):
                folder = path/'statistics'
                folder.mkdir(parents=True)
                for name, columns in (('Table_V', ['mean', 'fold_sd']),
                                      ('Table_V_folds', ['value']),
                                      ('V_model_differences', ['delta', 'low', 'high'])):
                    row = dict.fromkeys(columns, .5000499)
                    pd.DataFrame([dict(**row, n=7)]).to_csv(folder/(name+'.csv'), index=False)
            shared = {p: 'identical' for p in audit.FILES}
            with patch.object(audit, 'verify', return_value=dict(artifacts=shared)):
                audit.compare_previous(new, previous)
                pd.DataFrame([dict(mean=.5000501, fold_sd=.5000499, n=7)]).to_csv(
                    new/'statistics/Table_V.csv', index=False)
                with self.assertRaises(AssertionError):
                    audit.compare_previous(new, previous)
            changed = dict(shared)
            changed['figures/Figure_6.png'] = 'different'
            with patch.object(audit, 'verify', side_effect=[dict(artifacts=changed), dict(artifacts=shared)]):
                with self.assertRaisesRegex(ValueError, 'Figure_6'):
                    audit.compare_previous(new, previous)

    def test_reject_classification_regression_even_if_provenance_matches(self):
        with TemporaryDirectory() as tmp:
            base, combined = Path(tmp)/'base', Path(tmp)/'combined'
            for folder in (base, combined):
                folder.mkdir()
            def recorded(path):
                return dict(outputs=defaultdict(lambda: 'same', {
                    'tables/Table_II.tex': path.parent.name}))
            def digest(path):
                if path.name == 'Table_II.tex':
                    return path.parent.parent.name
                return 'same'
            info = dict(artifacts=dict.fromkeys(audit.FILES, 'same'))
            with (patch.object(audit, 'read', side_effect=recorded),
                  patch.object(audit, 'verify', return_value=info),
                  patch.object(audit, 'sha', side_effect=digest)):
                with self.assertRaisesRegex(ValueError, 'Table_II.tex'):
                    audit.compare_combined(Path(tmp), combined, base)
