import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from kneeoa import refits
from kneeoa.methods.ours.p0 import inventory
from kneeoa.numerics import __main__ as numerics, grid
from kneeoa.numerics.bundle import verify
from kneeoa.publication.inventory import FIGURES
from kneeoa.publication.release import confirm, expected
from kneeoa.publication.release import inventory as assets


class RefitIsolation(unittest.TestCase):
    def test_grid_cli_uses_refit_path_but_records_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p0 = root / "p0"
            models = {f"ours/{task}": refits.task_root(p0, task) for task in refits.PRIMARY}
            for name, model in models.items():
                train = model / "train"
                train.mkdir(parents=True)
                (train / "completed.json").write_text(json.dumps({"model": name}))

            config = root / "inputs.json"
            inputs = dict(refit=p0, models=models, grid41=root / "grid")
            config.write_text(json.dumps(inputs, default=str))
            out = root / "numbers"
            argv = ["kneeoa.numerics", "grid", "--config", str(config), "--out", str(out)]
            with (
                patch("sys.argv", argv),
                patch("os.umask"),
                patch.object(refits, "verified") as verified,
                patch.object(grid, "analyze", autospec=True) as analyze,
            ):
                analyze.return_value = (
                    [{"delta": 1.0}] * 8, range(80), range(4), [("OARSI macro", 1.0, 0.5, 1.5)]
                )
                numerics.main()

            self.assertCountEqual(
                verified.call_args_list, [call(p0, task, "oai") for task in refits.PRIMARY]
            )
            analyze.assert_called_once_with(
                root / "grid", models, {}, draws=10000, seed=20261216, refit=p0
            )
            manifest = verify(out / "grid")
            self.assertEqual(
                manifest["settings"], dict(draws=10000, seed=20261216, refit=refits.identity(p0))
            )
            self.assertEqual(
                set(manifest["statistics"]), {"grid_comparison.csv", "grid_contrasts.csv"}
            )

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
