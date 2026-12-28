from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kneeoa.numerics.bundle import Bundle, verify
from kneeoa.numerics.reference import compare_rows


class BundleTests(unittest.TestCase):
    def test_rounding_cannot_hide_drift(self):
        expected = [dict(label="KL", value="0.50001")]
        for label, value in (("KL", "0.50002"), ("JSN", "0.50001"), ("KL", "nan")):
            with self.assertRaises(ValueError):
                compare_rows([dict(label=label, value=value)], expected)
        self.assertEqual(compare_rows(expected, expected)["max_abs_error"], 0)

    def test_layout_independence_and_tamper_detection(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = Bundle(root, "example")
            out.write("means", [dict(mean=0.456789)])
            out.finish(None)
            original = verify(out.root)
            (root / "caption.tex").write_text("first")
            (root / "caption.tex").write_text("second")
            self.assertEqual(verify(out.root), original)
            with self.assertRaises(FileExistsError):
                Bundle(root, "example")
            (out.root / "means.csv").write_text("mean\n0.46\n")
            with self.assertRaises(ValueError):
                verify(out.root)
