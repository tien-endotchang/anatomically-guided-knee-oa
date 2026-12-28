"""Content checks for the primary manuscript workflow. No legacy assets or subject IDs."""
from pathlib import Path

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha

METHOD = "positive-hirescam-p0-scheme-c-v1"
METRICS = ["sparseness", "faithfulness", "avg_sensitivity", "random_logit_ssim"]
SELECTION = "075164d194d601c2f5e0e4a8a75970996782ef10343789d95a7c209bd404f7a3"
STAGES = {
    "anatomy": ["statistics/" + name + ".csv" for name in
                ("Table_IV", "IV_model_differences", "IV_scaling")],
    "quantus": ["statistics/" + name + ".csv" for name in
                ("Table_V", "Table_V_folds", "V_model_differences", "V_targets")],
    "figures": ["statistics/Figure_6_selection.csv", "statistics/display_check.csv",
                "figures/Figure_6.pdf", "figures/Figure_6.png", "figures/Figure_7.pdf",
                "figures/Figure_7.png", "supplementary/Figure_6_A.pdf"],
}
FILES = [name for names in STAGES.values() for name in names] + [
    "tables/Table_IV.tex", "tables/Table_V.tex", "tables/Quantus_text.tex",
    "figures/Figure_6.tex", "figures/Figure_7.tex", "manuscript/Methods.tex",
    "manuscript/Results.tex", "manuscript/Discussion.tex", "manuscript/Figure_notes.tex",
    "manuscript/sources.bib", "supplementary/Supplement_tables.tex", "Review.tex",
    *(f"supplementary/Table_S{i}.tex" for i in range(1, 10)),
]


def hashes(root, names):
    return {k: sha(root / k) for k in names}


def verify(root):
    manifest = read(root / "manifest.json")
    expected = dict(method=METHOD, metrics=METRICS, protocol=PORTABLE_SHA256,
                    selection=SELECTION, coverage="native", display="B", target="clean_predicted_kl")
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Wrong attribution, selection, protocol or Quantus settings")
    names = FILES + (["Review.pdf"] if manifest["compiled"] else [])
    if manifest["artifacts"] != hashes(root, names):
        raise ValueError("Modified or incomplete HiResCAM output")
    return manifest


def source_hashes():
    src = Path(__file__).resolve().parents[2]
    return hashes(src, [str(p.relative_to(src)) for p in sorted((src / "kneeoa").rglob("*"))
                        if p.suffix in (".py", ".tex", ".bib")])
