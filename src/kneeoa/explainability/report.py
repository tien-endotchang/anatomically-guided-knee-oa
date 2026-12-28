"""Compile an isolated manuscript release without importing any legacy frozen figure or table."""
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from . import tables
from .workflow import MODELS


def estimate(row):
    return r"$%+.4f$ (95\%% CI $%.4f$ to $%.4f$)" % (row.delta, row.low, row.high)


def text(output, frames):
    iv, di, v, dv = frames
    d = output / "manuscript"
    sel = pd.read_csv(output / "statistics/Figure_6_selection.csv")
    good = sel[[name + "_correct" for name in MODELS]].to_numpy()
    if len(sel) != 9 or not (good >= 0).all() or not (good <= 5).all():
        raise ValueError("Expected nine fixed examples and five fit decisions per cell")
    (d / "Figure_notes.tex").write_text(rf"""\paragraph{{Display and selection.}}
We retained nine previously selected knees from distinct participants, one per specified KL and medial/lateral JSN stratum.
The selection required correct classification by each model after averaging class probabilities across fits.
Across the 27 panels, {good.sum()} of 135 fit predictions were correct and {(good < 5).sum()} panels combined different predicted targets.
Selection favors shared successes. The quantitative cohorts did not depend on these choices.
For Fig.~\ref{{fig:klmaps}} only, we applied Gaussian smoothing after averaging the five maps in source coordinates.
The standard deviation was $(d-1)/8$ pixels for rounded patch width $d$, shared across models for a knee.
Each smoothed map was divided by its own whole-knee peak. Color intensity cannot be compared across panels as absolute attribution.
""")
    def gap(k):
        return estimate(di.loc[("2-4", k, "original", *MODELS[1:])])
    def prob(g):
        return estimate(dv.loc[(g, "faithfulness", *MODELS[1:])])
    def values(g):
        means = [v.loc[(g, "faithfulness", model), "mean"] for model in MODELS]
        return f"{means[0]:.4f} for KL-only, {means[1]:.4f} for Joint and {means[2]:.4f} for Tiulpin 2018"
    joint = iv.loc["2-4", "Joint_original"]
    ti = iv.loc["2-4", "Tiulpin_original"]
    n = (joint > ti).sum()
    (d / "Results.tex").write_text(rf"""\paragraph{{Anatomical associations.}}
In reference KL 2--4, Joint had higher point estimates than Tiulpin 2018 for {n} of eight endpoints.
The paired differences in Spearman correlation were {gap('JSN')} for JSN and {gap('OS')} for osteophytes.
The medial JSN difference was {gap('JSNM')}, while the medial tibial osteophyte difference was {gap('OSTM')}.

\paragraph{{Perturbation results.}}
Mean probability faithfulness across all grades was {values("all")}.
The Joint minus Tiulpin difference was {prob("all")}. Within KL 2--4 the means were {values("2-4")}, with a paired difference of {prob("2-4")}.
""")
    (d / "Discussion.tex").write_text(r"""\paragraph{Interpretation.}
The compartment intervals and the KL 2--4 probability faithfulness interval included zero.
Joint showed greater variation across class targets, while Tiulpin had more concentrated maps and lower sensitivity to noise.
These measures capture distinct properties. Neither the selected examples nor the intensity correlations establish lesion localization accuracy.
The MIL head is nonlinear, so guarantees for a linear classifier acting on the final feature maps do not directly apply.
""")
    (output / "tables/Quantus_text.tex").write_text(
        "\\input{manuscript/Results}\n\\input{manuscript/Discussion}\n\\input{manuscript/Figure_notes}\n")


def build(output, compile_pdf=True):
    templates = Path(__file__).with_name("tex")
    for directory, names in {
        "": ("Review.tex",), "manuscript": ("Methods.tex", "sources.bib"),
        "figures": ("Figure_6.tex", "Figure_7.tex"), "supplementary": ("Supplement_tables.tex",),
    }.items():
        for name in names:
            shutil.copyfile(templates / name, output / directory / name)
    frames = tables.load(output / "statistics")
    tables.render(output, frames)
    text(output, frames)
    if compile_pdf:
        subprocess.run(["tectonic", "--only-cached", "--keep-logs", "Review.tex"],
                       cwd=output, check=True)
