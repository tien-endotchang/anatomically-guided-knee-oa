"""Full-study header checks use the same spacing and cohort rules as the readers."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pydicom

from kneeoa.data.oai_headers import check_headers, spacing
from kneeoa.methods.densenet_drs import roi as dense
from kneeoa.methods.hcgn import roi as hcgn
from kneeoa.methods.tiulpin2018 import roi as t18
from kneeoa.methods.tiulpin2020 import roi as t20


class Header(dict):
    PhotometricInterpretation = "MONOCHROME2"
    pixel_array = np.arange(100, dtype=np.uint16).reshape(10, 10)


class HeaderTests(unittest.TestCase):
    def test_spacing_matches_all_roi_readers(self):
        for primary in ([0.1, 0.1], [0.1, 0.2], None, "0.1 0.1", [0.1], [0, 1], [-1, 1],
                        [np.nan, 1], [np.inf, 1]):
            ds = Header(ImagerPixelSpacing=primary, PixelSpacing=[0.2, 0.2])
            with self.subTest(primary=primary), patch.object(pydicom, "dcmread", return_value=ds):
                tag, pair = spacing(ds)
                for reader in (dense, hcgn, t18, t20):
                    _, geo = reader.read_xray("fixture.dcm")
                    self.assertEqual(tag, geo["spacing_tag"])
                    np.testing.assert_array_equal(pair, geo["spacing_mm"])

    def setUp(self):
        base = dict(Rows=10, Columns=20, SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2")
        self.records = {
            "dev": dict(base, PixelSpacing=[0.2, 0.1]),
            "one": dict(base, PixelSpacing=[0.2, 0.2], PatientID="one", SOPInstanceUID="1.2.3"),
            "two": dict(base, ImagerPixelSpacing=[0.1, 0.1], PatientID="two", SOPInstanceUID="1.2.4"),
        }
        self.records["one"]["PhotometricInterpretation"] = "MONOCHROME1"

    def check(self):
        def read(path, **kwargs):
            self.assertTrue(kwargs["stop_before_pixels"])
            tags = kwargs["specific_tags"]
            for tag in ("PatientID", "SOPInstanceUID"):
                self.assertEqual(tag in tags, path.stem != "dev")
            self.assertNotIn("PixelData", tags)
            return self.records[path.stem]

        with patch.object(pydicom, "dcmread", side_effect=read) as reader, redirect_stdout(io.StringIO()) as log:
            check_headers(Path("images"), set(self.records), {"one", "two"})
            self.assertEqual(reader.call_count, 3)
            return log.getvalue()

    def test_development_needs_neither_test_identifiers_nor_isotropy(self):
        report = self.check()
        self.assertIn("2 matching PatientIDs, 2 unique SOPInstanceUIDs", report)
        self.assertIn("ImagerPixelSpacing 1, PixelSpacing fallback 1", report)
        self.assertIn("MONOCHROME1 1, MONOCHROME2 1", report)
        self.assertNotIn("1.2.3", report)

    def test_invalid_or_missing_spacing_without_fallback(self):
        for value in (None, [0, 1], [-1, 1], [1, np.nan], [1, np.inf], [1], "bad"):
            with self.subTest(value=value):
                self.records["dev"]["PixelSpacing"] = value
                with self.assertRaisesRegex(ValueError, "missing valid pixel spacing"):
                    self.check()

    def test_first_valid_pair_wins_even_when_only_fallback_is_isotropic(self):
        self.records["one"]["ImagerPixelSpacing"] = [0.1, 0.2]
        with self.assertRaisesRegex(ValueError, "non-isotropic test spacing"):
            self.check()

    def test_invalid_baseline_headers(self):
        for key, value in (("Rows", 0), ("Columns", 0), ("SamplesPerPixel", 3), ("NumberOfFrames", 2),
                           ("PhotometricInterpretation", "RGB")):
            with self.subTest(key=key), patch.dict(self.records["dev"], {key: value}):
                with self.assertRaisesRegex(ValueError, "dimensions|PhotometricInterpretation"):
                    self.check()

    def test_missing_mismatched_or_duplicate_identifiers(self):
        for key, value, error in (
            ("PatientID", "wrong", "PatientID mismatch"),
            ("SOPInstanceUID", "1.2.4", "duplicate test SOPInstanceUID"),
            ("SOPInstanceUID", " ", "missing test SOPInstanceUID"),
            ("SOPInstanceUID", None, "missing test SOPInstanceUID"),
        ):
            with self.subTest(value=value), patch.dict(self.records["one"], {key: value}):
                with self.assertRaisesRegex(ValueError, error) as caught:
                    self.check()
                self.assertNotIn("1.2.4", str(caught.exception))
        del self.records["one"]["PatientID"]
        del self.records["two"]["SOPInstanceUID"]
        with self.assertRaisesRegex(ValueError, "missing test SOPInstanceUID.*test PatientID mismatch"):
            self.check()

    def test_unreadable_header(self):
        with patch.object(pydicom, "dcmread", side_effect=pydicom.errors.InvalidDicomError()):
            with self.assertRaisesRegex(ValueError, "unreadable DICOM header"):
                check_headers(Path("images"), {"a"}, {"a"})
