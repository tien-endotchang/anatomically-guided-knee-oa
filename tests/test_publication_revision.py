"""Data-free regression checks for the revised study outputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from kneeoa.explainability import statistics as original
from kneeoa.numerics.kl import scores, standardize
from kneeoa.numerics.resampling import DRAWS, contrast, weights
from kneeoa.publication.drawing import register
from kneeoa.publication.inventory import FIGURES, paper_assets
from kneeoa.publication.overview import TILES, draw_overview
from kneeoa.publication.release import confirm, expected, inventory
from kneeoa.publication.tables import display


class RevisionTests(unittest.TestCase):
    def test_conditional_predictions_and_expected_disagreement(self):
        target = np.diag([4, 2, 3, 1, 1])
        observed = np.diag([1, 2, 3, 4, 5])
        observed[0, 2] = 1
        before = observed.copy()
        adjusted, p, q, ratio = standardize(target, observed)
        np.testing.assert_array_equal(observed, before)
        np.testing.assert_allclose(adjusted.sum(1) / observed.sum(), p)
        np.testing.assert_allclose(q * ratio, p)
        self.assertAlmostEqual(adjusted[0, 0], adjusted[0, 2])
        self.assertAlmostEqual(adjusted.sum(), observed.sum())
        # Compare with literal replicated counts, recomputing both marginals.
        replicated = np.diag([2, 2, 3, 1, 1])
        replicated[0, 2] = 2
        for field in ("accuracy", "qwk", "observed_mse", "expected_mse"):
            self.assertAlmostEqual(scores(adjusted)[field], scores(replicated)[field])

    def test_reject_missing_reference_grade(self):
        for bad in [np.diag([1, 2, 3, 0, 4]), np.ones((4, 4))]:
            with self.assertRaises(ValueError):
                standardize(np.eye(5), bad)

    def test_paired_bootstrap_preserves_historical_first_draws(self):
        ids = np.array([10, 10, 20, 30])
        sample = weights(ids, 20261225)
        self.assertEqual(sample.shape, (10001, len(ids)))
        np.testing.assert_array_equal(sample[:, 0], sample[:, 1])
        old = original.weights(ids, 20261225)
        self.assertEqual(len(old), 2001)
        np.testing.assert_array_equal(sample[: len(old)], old)
        self.assertEqual(contrast(sample[:, 0], sample[:, 1])["finite_draws"], DRAWS)
        with self.assertRaises(ValueError):
            contrast(old[:, 0], old[:, 1])

    def test_figures_and_tables(self):
        self.assertEqual(FIGURES["4"], ("7a", "7b"))
        self.assertEqual(FIGURES["7"], ("6",))
        files = paper_assets()
        self.assertEqual(len(files), 30)
        self.assertTrue(files <= expected("all", False))
        self.assertTrue({"tables/Table_Agreement.tex", "tables/Table_S7.tex"} <= files)
        self.assertEqual(display("delta", 77.7648 - 71.2881), "+6.48")

    def test_proof_requires_both_new_fragments_and_current_order(self):
        with TemporaryDirectory() as directory:
            root, proof = (Path(directory) / p for p in ("assets", "paper"))
            for folder, names in (
                (root, expected("all", False)),
                (proof, paper_assets()),
            ):
                for n in names:
                    (folder / n).parent.mkdir(parents=True, exist_ok=True)
                    (folder / n).write_text(n)
            meta = {
                "action": "all",
                "extra": False,
                "manuscript_figures": FIGURES,
                "artifacts": inventory(root, "all", False),
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(meta))
            confirm(root, proof)
            for name in ("tables/Table_S7.tex", "tables/Table_Agreement.tex"):
                (proof / name).write_text("stale")
                with self.assertRaisesRegex(ValueError, "Proof mismatch"):
                    confirm(root, proof)
                (proof / name).write_text(name)
            meta["manuscript_figures"] = {}
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "figure order"):
                confirm(root, proof)

    def test_editable_overview(self):
        register()
        self.assertEqual(TILES, (12, 15, 37))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("radiograph_bf74", "joint_smoothed_bf74"):
                Image.new("RGB", (87, 112)).save(root / (name + ".png"))
            for name in ("patches", "overlays"):
                (root / name).mkdir()
                for i in TILES:
                    Image.new("RGB", (16, 16)).save(root / name / f"{i:02d}.png")
            draw_overview(root, root / "example.pdf")
            svg = ElementTree.parse(root / "example.svg")
            self.assertEqual(len(svg.findall(".//{*}image")), 8)
            self.assertEqual(len(svg.findall(".//{*}g[@id='MIL']")), 1)
            text = " ".join(svg.getroot().itertext())
            self.assertIn("KL attribution", text)
            self.assertIn("One fold", text)
            self.assertNotIn("One fit", text)
            self.assertNotIn("Smoothed five-fit mean", text)
            self.assertTrue((root / "example.pdf").read_bytes().startswith(b"%PDF"))
