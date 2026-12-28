import json
import tempfile
import unittest
from pathlib import Path

from kneeoa import refits
from kneeoa.methods.ours.p0 import inventory
from kneeoa.publication.inventory import FIGURES
from kneeoa.publication.release import confirm, expected
from kneeoa.publication.release import inventory as assets


class RefitIsolation(unittest.TestCase):
    def test_explicit_scope_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            weights = d / "weights"
            cache = d / "cache"
            cache.mkdir()
            for task in refits.PRIMARY:
                folder = refits.task_root(weights, task) / "train"
                folder.mkdir(parents=True)
                (folder / "completed.json").write_text("{}")
                with self.assertRaises(ValueError):
                    inventory(folder, task)
            with refits.attribution(weights):
                refits.mark(cache, weights)
                with self.assertRaises(ValueError):
                    refits.load_selected(d / "bad", {}, "kl", 1, "cpu", "kl", "per_knee")
            self.assertIsNone(refits.active_root())
            with self.assertRaises(ValueError):
                refits.check_marker(cache, None)
            (folder / "completed.json").write_text('{"x":"changed"}')
            with self.assertRaises(ValueError):
                refits.mark(cache, weights)

    def test_paper_proof_rejects_marked_refit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in expected("all", False):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            info = dict(
                action="all",
                extra=False,
                manuscript_figures=FIGURES,
                refit={"kl": "x"},
                artifacts=assets(root, "all", False),
            )
            (root / "manifest.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "Refits"):
                confirm(root, root)
