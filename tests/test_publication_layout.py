"""The manuscript and S3 note use the same calculated values as the tables."""
import unittest

from kneeoa.numerics.archives import FEATURES
from kneeoa.publication.tables import LAYOUT, mode_note
from kneeoa.publication.values import table_fields


class LayoutTests(unittest.TestCase):
    def test_intervals_remain_available_to_the_text(self):
        raw = {"oai/paired": 1, "most/paired": 2, "test": 3}
        for cohort in ("oai", "most"):
            for head in FEATURES:
                raw[f"{cohort}/{head}/mode"] = [0, 75.]
        fields = table_fields(raw)
        self.assertEqual(set(fields), {"constant/modes", "test"})
        self.assertEqual(len(fields["constant/modes"]), 12)
        self.assertEqual(raw["oai/paired"], 1)
        self.assertIn("oai/ostm/mode", raw)
        self.assertIn("every feature", mode_note(fields["constant/modes"]))
        del raw["most/ostm/mode"]
        with self.assertRaises(KeyError):
            table_fields(raw)

    def test_mode_note_tracks_the_data(self):
        modes = {("most", "osfl"): [1, 50.125]}
        note = mode_note(modes)
        self.assertIn("OSFL", note)
        self.assertIn("MOST", note)
        self.assertIn(r"grade~1 yielded 50.12\%", note)
        modes[("oai", "jsnl")] = [2, 48.266]
        note = mode_note(modes)
        self.assertIn("OSFL on MOST", note)
        self.assertIn(r"JSNL on OAI (grade~2, 48.27\%)", note)

    def test_manuscript_headings_and_support(self):
        table = (LAYOUT / "Table_II.tex").read_text()
        self.assertIn("Model & Task & Parameters", table)
        self.assertIn("{Input}", table)
        self.assertIn("{(KiB)}", table)
        self.assertEqual(table.count("Weighted F1"), 2)
        self.assertNotIn("klCI", table)
        self.assertIn(r"Tiulpin 2020 (\StudyCell{n}{ensemble/Tiulpin 2020/Joint/members})", table)
        s3 = (LAYOUT / "Table_S3.tex").read_text()
        self.assertIn("Always grade 0", s3)
        self.assertIn(r"\StudyCell{modeNote}{constant/modes}", s3)
        self.assertNotIn("46.30", s3)
        for text in ("Compartment-level associations", "Region-level associations"):
            self.assertIn(text, (LAYOUT / "Table_IV.tex").read_text())
        for text in ("A. Native coverage", "B. Common coverage"):
            self.assertIn(text, (LAYOUT / "Table_S4.tex").read_text())
