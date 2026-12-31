"""Mario setup guards. No network, CUDA or changes to an existing job."""

import importlib.util
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kneeoa.config import ROOT
from kneeoa.methods.tiulpin2020.model import WEIGHTS, sha

SETUP = runpy.run_path(str(ROOT / "scripts/methods/tiulpin2020/mario.py"))


class Launcher(unittest.TestCase):
    def test_fresh_packages_are_importable_without_restarting(self):
        # The launcher puts a missing packages directory on PYTHONPATH
        # before pip creates it. Python caches a failed lookup for that path.
        name = "_tiulpin_launcher_probe"
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            target = job / "packages"

            def install(cmd, check):
                stage = Path(cmd[cmd.index("--target") + 1])
                stage.mkdir()
                (stage / (name + ".py")).write_text("installed = True")
                metadata = stage / (name + "-1.0.dist-info")
                metadata.mkdir()
                (metadata / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")

            with (
                patch.object(sys, "path", [str(target), *sys.path]),
                patch.dict(sys.path_importer_cache),
                patch.dict(SETUP["EXTRAS"], {name: "1.0"}, clear=True),
                patch("subprocess.run", side_effect=install) as pip,
            ):
                self.addCleanup(sys.modules.pop, name, None)
                self.assertIsNone(importlib.util.find_spec(name))
                self.assertIsNone(sys.path_importer_cache[str(target)])
                SETUP["extras"](job)
                self.assertTrue(importlib.import_module(name).installed)
                SETUP["extras"](job)
                pip.assert_called_once()

    def test_device_guard(self):
        for device in ("", "0,1"):
            result = subprocess.run(
                ["bash", str(ROOT / "command_tiulpin2020.txt")],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("one available GPU", result.stderr)

    def test_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "command_tiulpin2020.txt"
            launcher.write_bytes((ROOT / launcher.name).read_bytes())
            runner = root / "scripts/methods/tiulpin2020/run.sh"
            runner.parent.mkdir(parents=True)
            runner.write_text(
                'echo "training on $CUDA_VISIBLE_DEVICES"\ntouch "$JOB"/{oai,most,gpu,study}_summary.json'
            )
            (root / "git").write_text("#!/bin/bash\necho fake")
            (root / "nvidia-smi").write_text(r"""#!/bin/bash
case "$*" in
    *--query-compute-apps*) echo "$PIDS"; exit "$STATUS" ;;
    *--query-gpu=uuid\ --format*) echo "GPU-test-$2" ;;
    *) echo devices ;;
esac
""")
            for name in ("git", "nvidia-smi"):
                (root / name).chmod(0o700)

            def launch(device=None, pids="", status=0, choice="2"):
                env = dict(
                    os.environ,
                    PATH=tmp + ":" + os.environ["PATH"],
                    PIDS=pids,
                    STATUS=str(status),
                )
                env.pop("CUDA_VISIBLE_DEVICES", None)
                if device is not None:
                    env["CUDA_VISIBLE_DEVICES"] = device
                return subprocess.run(
                    ["bash", str(launcher)],
                    env=env,
                    input=choice + "\n",
                    capture_output=True,
                    text=True,
                )

            for result in (launch(choice=""), launch(pids="123"), launch(status=1)):
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("training on", result.stdout)
            for device, expected in [(None, "GPU-test-2"), ("3", "3")]:
                result = launch(device)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("training on " + expected, result.stdout)
                (root / "runs/tiulpin2020_scheme_c/study_summary.json").unlink()

    def test_weight_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "sample.safetensors"
            path.write_bytes(b"expected")
            checksum = sha(path)
            path.write_bytes(b"corrupt")
            with (
                patch.dict(WEIGHTS, {"sample": checksum}, clear=True),
                patch("subprocess.run") as command,
            ):
                with self.assertRaisesRegex(ValueError, "existing file"):
                    SETUP["weights"](folder)
                command.assert_not_called()
                self.assertEqual(path.read_bytes(), b"corrupt")

    def test_staged_download(self):
        def download(cmd, check):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"download")

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dest = folder / "sample.safetensors"
            with (
                patch.dict(WEIGHTS, {"sample": "wrong"}, clear=True),
                patch("subprocess.run", side_effect=download) as command,
            ):
                with self.assertRaisesRegex(ValueError, "ImageNet download"):
                    SETUP["weights"](folder)
                self.assertFalse(dest.exists())
                ref = folder / "expected"
                ref.write_bytes(b"download")
                WEIGHTS["sample"] = sha(ref)
                SETUP["weights"](folder)
                SETUP["weights"](folder)
                self.assertEqual(command.call_count, 2)
                self.assertEqual(dest.read_bytes(), ref.read_bytes())
