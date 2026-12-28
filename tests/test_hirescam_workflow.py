"""Small deterministic protocol tests, independent of private radiographs and weights."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from skimage.metrics import structural_similarity

from kneeoa.explainability.sampling import METRICS, random_batches
from kneeoa.explainability import release
from kneeoa.explainability.anatomy import native_scores
from kneeoa.explainability.figures import display_b
from kneeoa.explainability.perturb import check_maps, masks, noise, score_block, ssim
from kneeoa.explainability.quantus import summarize
from kneeoa.explainability.statistics import midranks
from kneeoa.explainability.workflow import available, save_block


class Protocol(unittest.TestCase):
    def test_peak_after_averaging(self):
        # Folds peak on different sides. Mean includes a covered zero.
        pixels = np.array([[1, 1, 1, 0, 0], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]], float)
        keep = np.ones(3, bool)
        medial = np.array([True, False, False])
        grid = (None, None, None, None, medial, np.tile(medial, (6, 1)), keep, keep,
                np.tile(pixels, (1, 2)), pixels)
        scores = native_scores(grid)
        np.testing.assert_allclose(scores[0, 0], [.6, 1.8, 1.])
        np.testing.assert_allclose(scores[1, 2], [.2, .6, 1/3])

    def test_display_only(self):
        x = np.zeros((3, 30, 30))
        x[:, 8, 8] = [.5, .4, .2]
        x[:, 20, 20] = [.2, .4, .1]
        original = x.copy()
        y, peaks = display_b(x, 2.5)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(y.max((1, 2)), np.ones(3))
        for i in range(3):
            a = gaussian_filter(x[i], 2.5)
            np.testing.assert_allclose(peaks[i], a.max())
            np.testing.assert_allclose(y[i], a / a.max(), atol=1e-7)
        with self.assertRaises(ValueError):
            display_b(x*0, 2.5)

    def test_bootstrap_midranks(self):
        x = np.array([3, 1, 1, 4, 0])
        w = np.array([[1, 2, 1, 0, 3], [2, 1, 1, 2, 1]])
        for r, count in zip(midranks(x, w), w):
            ranks = rankdata(np.repeat(x, count))
            np.testing.assert_allclose(np.repeat(r, count), ranks-ranks.mean())

    def test_paired_valid_observations_and_fit_means(self):
        n = 90
        data = dict(grade=np.repeat([2, 3, 4], n//3), person=np.arange(n)//2)
        a = np.ones((n, 5, 3, 4))
        a[:, 0] = 0.
        a[0, 0, 0, 1] = np.nan
        result, folds, contrasts = summarize(a, data)
        self.assertEqual((len(result), len(folds), len(contrasts)), (60, 300, 60))
        for r in result:
            if r["group"] == "2" and r["metric"] == "faithfulness":
                self.assertEqual(r["valid_pairs"], 149)
                self.assertAlmostEqual(r["mean"], .8)
                self.assertAlmostEqual(r["fold_sd"], .4)

    def test_primary_scores_and_cross_plane_boundaries(self):
        self.assertEqual(list(METRICS), release.METRICS)
        rng = np.random.default_rng(9)
        a, b = rng.random((2, 2, 3, 16, 16), dtype=np.float32)
        oracle = [np.mean([structural_similarity(x, y, data_range=1., win_size=7)
                            for x, y in zip(u, v, strict=True)]) for u, v in zip(a, b, strict=True)]
        np.testing.assert_allclose(ssim(a, b), oracle, atol=2e-7)
        raw = rng.random((2, 15, 41, 4, 4), dtype=np.float32)
        raw[:, 1:] = raw[:, :1]
        clean = np.ones((2, 5), np.float32)
        perturbed = np.ones((100, 2, 5), np.float32)
        out = score_block(False, np.array([0, 1]), masks(False, 0, 2, 2), clean, perturbed, raw)
        self.assertEqual(out.shape, (2, 4))
        self.assertTrue(np.isnan(out[:, 1]).all())
        np.testing.assert_allclose(out[:, 2:], [[0., 1.], [0., 1.]], atol=1e-6)

    def test_original_random_streams(self):
        slots = masks(False, 1, 2, 17)
        rng = np.random.RandomState(1463)
        np.testing.assert_array_equal(slots[0, 0], rng.choice(10496, 256, replace=False))
        x = torch.full((2, 41, 16, 16), .5)
        noisy = next(noise(x, False, 1, 17))
        expected = np.random.RandomState(1043).uniform(-.005, .005, x.shape)
        np.testing.assert_array_equal(noisy.numpy(), (.5 + expected).astype("f"))
        # Tiulpin batch 1 begins at row 64, four rows into D2 stream group 4.
        rng = np.random.RandomState(4463)
        for _ in range(5):
            expected = rng.choice(32768, 816, replace=False)
        np.testing.assert_array_equal(masks(True, 1, 1, 65)[0, 0], expected)

    def test_map_and_cache_guards(self):
        ref = np.ones((2, 41, 16, 16))
        with self.assertRaises(ValueError):
            check_maps(ref*.96, ref, False)
        with self.assertRaises(ValueError):
            check_maps(ref*.999, ref, True)
        with TemporaryDirectory() as directory:
            p = Path(directory)/"fold.npz"
            save_block(p, ["current", 1], scores=np.zeros(2))
            self.assertTrue(available(p, ["current", 1]))
            with self.assertRaises(ValueError):
                available(p, ["legacy", 1])
            p.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                available(p, ["current", 1])

    def test_reject_legacy_assets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"manifest.json").write_text(json.dumps(dict(method="gradcam")))
            with self.assertRaises(ValueError):
                release.verify(root)

    def test_streams_match_old_per_knee_including_resume(self):
        # Exercise cuts inside groups, including 1792:1794. Independent oracle.
        for seed, draw in [(463, lambda r,n: np.stack([r.choice(61, 8, replace=False) for _ in range(n)])),
                           (43, lambda r,n: r.uniform(-.005,.005,(n,2,3,3)))]:
            expected = []
            for i in range(0,1794,15):
                rng = np.random.RandomState(seed + 1000*(i//15))
                ref = np.stack([draw(rng, min(15,1794-i)) for _ in range(3)])
                expected.append(ref)
                same = random_batches(seed,i//15,min(15,1794-i),None,draw)
                np.testing.assert_array_equal(ref,np.stack([next(same) for _ in range(3)]))
            reference = np.concatenate(expected, axis=1)
            for i in reversed(range(0,1794,64)):
                draws = random_batches(seed,i//64,min(64,1794-i),1794,draw)
                np.testing.assert_array_equal(reference[:,i:i+64],np.stack([next(draws) for _ in range(3)]))

    def test_bn_and_selection_are_not_silently_changed(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from kneeoa.explainability import models
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / 'train'
            train.mkdir()
            (root / 'oai').mkdir()
            file = 'best_model_avg_kappa_fold1.pth'
            (train / (file + '.json')).write_text('{}')
            (train / 'training_complete_fold1.json').write_text('{}')
            report = root / 'oai/metrics.json'
            report.write_text(json.dumps(dict(selection='avg', checkpoints=[dict(file=file)])))
            with patch.object(models, 'load_fold') as loader:
                with self.assertRaisesRegex(ValueError, 'BN mode'):
                    models.load_ours(train, {}, 'kl_oarsi', 1, 'cpu', 'avg', 'per_knee')
                report.write_text(json.dumps(dict(selection='balanced')))
                with self.assertRaisesRegex(ValueError, 'selection'):
                    models.load_ours(train, {}, 'kl_oarsi', 1, 'cpu', 'avg', 'running')
                loader.assert_not_called()

    def test_table_stages_do_not_require_figure_selection(self):
        from kneeoa.explainability.__main__ import config_for, stage_binding
        with TemporaryDirectory() as directory:
            config = Path(directory) / "input.json"
            paths = dict.fromkeys(("dicom", "points", "h5", "splits", "ours", "scheme"), ".")
            for cfg in (paths, dict(paths, selection="missing.txt")):
                config.write_text(json.dumps(cfg))
                for action in ("prepare", "hirescam", "pilot", "anatomy", "quantus"):
                    self.assertNotIn("selection", config_for(action, config))
                for action in ("figures", "report", "all"):
                    with self.assertRaisesRegex(ValueError, "selection"):
                        config_for(action, config)
        for stage in ("quantus", "anatomy"):
            self.assertNotIn("selection", stage_binding(stage, {}))
        self.assertEqual(stage_binding("figures", {})["selection"], release.SELECTION)

    def test_cache_fingerprints_follow_numeric_dependencies(self):
        from unittest.mock import patch
        from kneeoa.explainability.fingerprint import implementation, sha
        stages = ("inputs", "clean", "perturb", "anatomy", "quantus", "figures")
        self.addCleanup(implementation.cache_clear)
        before = {s: implementation(s) for s in stages}
        for module, affected in (
                ("geometry", {"anatomy", "figures"}), ("cam", {"clean"}),
                ("sampling", {"perturb", "quantus"}), ("statistics", {"anatomy", "quantus"}),
                ("workflow", {"inputs"}), ("report", set())):
            implementation.cache_clear()
            with patch("kneeoa.explainability.fingerprint.sha",
                       side_effect=lambda p: "modified" if p.stem == module else sha(p)):
                changed = {s for s in stages if before[s] != implementation(s)}
            self.assertEqual(changed, affected)
