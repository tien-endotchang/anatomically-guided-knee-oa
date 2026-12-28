"""Manuscript numbering is independent of historical image filenames."""

FIGURES = {
    "1": ("1",),
    "2": ("2a", "2b", "2c", "2d"),
    "3": ("3a", "3b"),
    "4": ("7a", "7b"),
    "5": ("4",),
    "6": ("5",),
    "7": ("6",),
    "S1": ("S1",),
    "S2": ("S2",),
}
TABLES = ("I", "II", "III", "IV", "V", "VI", "S1", "S2", "S3",
          "S4", "S5", "S5b", "S5c", "S6", "S7", "Agreement")


def paper_assets():
    """Exclude alternate layouts and author-only graphics source files."""
    return {f"figures/Figure_{n}.pdf" for panels in FIGURES.values() for n in panels} | {
        f"tables/Table_{n}.tex" for n in TABLES
    }
