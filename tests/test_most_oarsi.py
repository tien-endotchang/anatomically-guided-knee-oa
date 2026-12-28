"""Private-data-free tests for the separate external evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from kneeoa.evaluation import most_oarsi as external
from kneeoa.evaluation.classification import score
from kneeoa.evaluation.most_oarsi import HEADS, arrays, replay, sample, sha, validate
from kneeoa.methods.tiulpin2020.experiment import arrays as legacy
from kneeoa.methods.tiulpin2020.model import predictions
from kneeoa.reporting.most_table import folds, panel


class TestExternal(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(['a_L', 'a_R', 'b_L', 'b_R', 'c_L'])
        self.labels = {h: np.arange(5) if h == 'kl' else np.array([0, 1, 2, 3, -999])
                       for h in HEADS}
        self.labels['osfl'] = np.array([0, 1, 2, -999, -999])
        self.z = {h: torch.eye(5, 5 if h == 'kl' else 4) for h in reversed(HEADS)}
        self.data = arrays(self.ids, self.labels, predictions(self.z))

    def test_ensemble_and_legacy(self):
        b = {h: x * 3 for h, x in self.z.items()}
        p = predictions(self.z, b)
        for h in HEADS:
            torch.testing.assert_close(p[h], (2 * self.z[h]).softmax(1))
        targets = {k: [i] for i, k in enumerate(self.ids)}
        old = legacy(self.ids, targets, 'most', self.z, b)
        self.assertEqual(set(old), {'ids', 'true_kl', 'pred_kl', 'prob_kl'})
        self.assertEqual(sample(self.ids, self.labels), list(range(5)))
        replay(arrays(self.ids, self.labels, p), old, slice(None))
        with self.assertRaises(ValueError):
            replay(self.data, old, slice(None))

    def test_reject_corrupt(self):
        for name, bad in [('ids', self.ids[::-1]), ('true_osfl', self.labels['ostl']),
                          ('true_jsnl', np.array([0, 1, 2, 3, 8])),
                          ('pred_ostm', np.zeros(5, int)), ('prob_osfm', np.eye(5)),
                          ('prob_ostl', np.full((5, 4), np.nan)), ('prob_jsnm', np.ones((5, 4)))]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate({**self.data, name: bad}, self.ids, self.labels)

    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records = []
            for i in range(1, 6):
                path = root / f'test_pred_fold{i}.npz'
                np.savez(path, **self.data)
                records.append(dict(fold=i, prediction=sha(path), replay=dict(changed=0, max_abs=0)))
            (root/'run.json').write_text(json.dumps(dict(model='ours', folds=records)))
            result = list(folds(root, 'ours', self.ids, self.labels))
            self.assertEqual(len(result), 5)
            self.assertEqual(result[0]['osfl']['n'], 3)
            self.assertEqual(result[0]['ostl']['n'], 4)
            self.assertEqual(result[0]['ostl']['kappa'], 1)
            path.unlink()
            with self.assertRaises(ValueError):
                list(folds(root, 'ours', self.ids, self.labels))

    def test_replay_policy(self):
        ref = dict(self.data)
        ref['prob_kl'] = self.data['prob_kl'].copy()
        ref['prob_kl'][0, :2] += [-0.001, 0.001]
        diff = external.kl_diagnostics(self.data, ref, slice(None))
        self.assertEqual(diff['changed'], 0)
        self.assertEqual(diff['above_atol'], 1)
        self.assertFalse(diff['strict_pass'])
        with self.assertRaises(ValueError):
            replay(self.data, ref, slice(None))
        with self.assertRaises(ValueError):
            external.kl_diagnostics(self.data, dict(ref, ids=self.ids[::-1]), slice(None))

    def test_cpu_boundary(self):
        idx, near = external.boundary_sample(self.data, self.data, self.labels)
        self.assertFalse(near['jsnl'][-1])  # Grade missing despite a tie.
        cpu = dict(self.data)
        p = self.data['prob_kl'].copy()
        p[0, :2] += [-0.001, 0.001]
        cpu['prob_kl'] = p
        with self.assertRaises(ValueError):
            list(external.cpu_comparison(1, self.data, self.labels, cpu, idx, near))

    def test_mps_archive(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            h5, labels = root/'source', root/'labels'
            h5.write_bytes(b'fixture')
            labels.write_bytes(b'csv')
            archive = root/'kl_oarsi/most'
            archive.mkdir(parents=True)
            out = root/'new'
            ref = {k: self.data[k] for k in ('ids', 'true_kl', 'pred_kl', 'prob_kl')}
            ref['prob_kl'] = ref['prob_kl'].copy()
            ref['prob_kl'][0] = ref['prob_kl'][0][[1, 0, 2, 3, 4]]
            ref['pred_kl'] = ref['prob_kl'].argmax(1)
            weights = ['a', 'b']
            scores = score(ref['true_kl'], ref['pred_kl'])
            metrics = dict(protocol_sha256=external.PORTABLE_SHA256, dataset='most',
                           task='kl_oarsi', checkpoints=[weights]*5, folds=[dict(kl=scores)]*5)
            (archive/'metrics.json').write_text(json.dumps(metrics))
            for i in range(1, 6):
                np.savez(archive/f'test_pred_fold{i}.npz', **ref)

            def member(args, fold, ids, labels):
                def predict(keys, batch, save_to=None):
                    if save_to:
                        for name in ('joint_a', 'joint_b'):
                            np.savez(save_to/f'{name}_{fold}.npz', ids=keys,
                                     **{h: v.numpy() for h, v in self.z.items()})
                    return predictions(self.z)
                return predict, weights

            args = SimpleNamespace(local_mps=True, refit=None, extra_seeds=None, model='tiulpin2020', device='mps',
                                   root=root, h5=h5, labels=labels, cache=root, out=out)
            with patch.object(external, 'cohort', return_value=(self.ids, self.labels)), \
                    patch.object(external, 'check_cache', return_value=external.MOST_MANIFEST), \
                    patch.object(external, 'tiulpin', side_effect=member), \
                    patch.object(external, 'read_fold'), patch.object(torch, 'set_num_threads'):
                external.run(args)
                with self.assertRaises(ValueError):
                    list(folds(out, 'tiulpin2020', self.ids, self.labels))
                args.mps_reference = archive
                args.tiulpin2020 = out
                args.cpu_checks = None
                args.mps_run_sha256 = sha(out/'run.json')
                evidence = {}
                result = list(folds(out, 'tiulpin2020', self.ids, self.labels,
                                    local=args, evidence=evidence))
                self.assertEqual(len(result), 5)
                self.assertEqual(evidence['kl'][0]['changed'], 1)
                self.assertEqual(len(evidence['cpu']), 35)
                np.savez(out/'joint_b_1.npz', ids=self.ids[::-1])
                with self.assertRaisesRegex(ValueError, 'order'):
                    list(folds(out, 'tiulpin2020', self.ids, self.labels, local=args))
                args.mps_run_sha256 = 'different'
                with self.assertRaisesRegex(ValueError, 'Unexpected MPS'):
                    list(folds(out, 'tiulpin2020', self.ids, self.labels, local=args))

    def test_panel(self):
        row = dict(n=4, accuracy_pct=90, weighted_f1_pct=88, qwk_pct=60,
                   accuracy_sd_pct=1, weighted_f1_sd_pct=2, qwk_sd_pct=3)
        rows = {('ours', h): row for h in HEADS}
        self.assertEqual(panel('draft', rows).count('---'), 18)
        rows.update({('tiulpin2020', h): dict(row, qwk_pct=80) for h in HEADS})
        self.assertEqual(panel('both', rows).count(r'\textbf{80.00'), 6)


class MemberExport(unittest.TestCase):
    def test_seven_heads_and_member_integrity(self):
        import tempfile
        from pathlib import Path

        import torch
        from kneeoa.evaluation.most_oarsi import HEADS, save_member
        from kneeoa.methods.ours.p0 import sha
        from kneeoa.numerics.oarsi import check_members

        ids = np.array(["x", "y"])
        logits = {k: torch.zeros(2, 5 if k == "kl" else 4) for k in HEADS}
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            meta = {"fold": 1, "members": {}}
            for name in ("joint_a", "joint_b"):
                save_member(dst, name, 1, ids, logits)
                file = dst / f"{name}_1.npz"
                meta["members"][file.name] = sha(file)
            check_members(dst, "tiulpin2020", 1, meta, required=True)
            for changes in ({"fold": 2}, {"members": {}}):
                with self.assertRaises(ValueError):
                    check_members(dst, "tiulpin2020", 1, meta | changes)
            file.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                check_members(dst, "tiulpin2020", 1, meta)
            logits["kl"][0, 0] = torch.nan
            with self.assertRaises(ValueError):
                save_member(dst, "s42", 1, ids, logits)
