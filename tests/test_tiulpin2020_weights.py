"""Exercise the public weight preparation tool without a network."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kneeoa.methods.tiulpin2020 import weights


class WeightFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root / "sample.safetensors"
        self.file.write_bytes(b"expected")
        registry = patch.dict(weights.WEIGHTS, {"sample": weights.sha(self.file)}, clear=True)
        registry.start()
        self.addCleanup(registry.stop)

    def test_offline_and_corrupt_existing(self):
        with patch.object(subprocess, "run") as get:
            weights.prepare(self.root)
            self.file.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "existing file"):
                weights.prepare(self.root, download=True)
            self.assertEqual(self.file.read_bytes(), b"corrupt")
            self.file.unlink()
            with self.assertRaises(FileNotFoundError):
                weights.prepare(self.root)
            get.assert_not_called()

    def test_only_verified_downloads_are_published(self):
        self.file.unlink()
        contents = iter([b"invalid", b"expected"])

        def fetch(command, check):
            self.assertTrue(check)
            staged = Path(command[command.index("-o") + 1])
            self.assertNotEqual(staged, self.file)
            staged.write_bytes(next(contents))

        with patch.object(subprocess, "run", side_effect=fetch) as get:
            with self.assertRaisesRegex(ValueError, "ImageNet download"):
                weights.prepare(self.root, download=True)
            self.assertEqual(list(self.root.iterdir()), [])
            weights.prepare(self.root, download=True)
            weights.prepare(self.root, download=True)
            self.assertEqual(self.file.read_bytes(), b"expected")
            self.assertEqual(get.call_count, 2)
