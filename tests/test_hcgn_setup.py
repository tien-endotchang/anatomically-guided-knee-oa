"""Offline setup checks. No model imports, network or study weights."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_hcgn", ROOT / "tools/setup_hcgn.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def digests(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


class HCGNSetup(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.package = self.root / tool.PACKAGE
        self.package.mkdir(parents=True)
        self.source = self.root / "source"
        self.raw = {name: b"# synthetic\n" * 250 for name in tool.UPSTREAM}
        for name, data in self.raw.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.expected = tool.assemble(self.raw)
        self.enterContext(patch.dict(tool.UPSTREAM, digests(self.raw)))
        self.enterContext(patch.dict(tool.STUDY, digests(self.expected)))
        self.fetch = self.enterContext(
            patch.object(tool, "fetch", side_effect=AssertionError("offline"))
        )

    def test_default_check_does_not_write(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            tool.setup(self.root)
        self.assertFalse(list(self.package.iterdir()))

    def test_restores_partial_set_and_skips_download_if_complete(self):
        kept = self.package / "model.py"
        kept.write_bytes(self.expected["model.py"])
        before = kept.stat().st_mtime_ns
        tool.setup(self.root, source=self.source)
        tool.setup(self.root, download=True)
        self.assertEqual(kept.stat().st_mtime_ns, before)
        self.assertEqual({f.name: f.read_bytes() for f in self.package.iterdir()}, self.expected)
        self.fetch.assert_not_called()

    def test_wrong_last_input_writes_nothing(self):
        (self.source / "gcn_lib/torch_edge.py").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            tool.setup(self.root, source=self.source)
        self.assertFalse(list(self.package.iterdir()))

    def test_wrong_assembled_output_writes_nothing(self):
        tool.STUDY["torch_edge.py"] = "0" * 64
        self.fetch.side_effect = self.raw.__getitem__
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            tool.setup(self.root, download=True)
        self.assertFalse(list(self.package.iterdir()))

    def test_local_edits_stop_before_download(self):
        edited = self.package / "torch_edge.py"
        edited.write_bytes(b"local edit")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            tool.setup(self.root, download=True)
        self.assertEqual(edited.read_bytes(), b"local edit")
        self.fetch.assert_not_called()

    def test_refuses_dangling_symlink(self):
        target = self.root / "outside"
        (self.package / "model.py").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "non-regular"):
            tool.setup(self.root, source=self.source)
        self.assertFalse(target.exists())
