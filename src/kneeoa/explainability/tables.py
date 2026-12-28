"""Generate manuscript and supplementary tables from the verified numerical exports."""
import numpy as np
import pandas as pd

from .sampling import METRICS

from .anatomy import REGIONS, SHORT
from .statistics import PAIRS
from .workflow import MODELS, SCALES

FEATURES = ("JSN", "OS", *REGIONS)
LABELS = ("Sparseness (Gini)", "Probability faithfulness", r"Sensitivity ($\pm0.005$)", "Cross-class SSIM")
STRATA = ("2", "3", "4", "2-4")
DIMENSIONS = {"all": (1794, 902), "2-4": (786, 524), "2": (473, 360), "3": (254, 200), "4": (59, 59)}


def row(*cells):
    return " & ".join(cells) + r" \\"


def section(n, title):
    return r"\hline\multicolumn{%d}{l}{\textit{%s}} \\" % (n, title)


def table(title, label, columns, rows, note):
    return "\n".join([
        r"\begin{table*}[t]\centering\footnotesize",
        r"\caption{" + title + r"}\label{tab:" + label + "}",
        r"\setlength{\tabcolsep}{1.9pt}\renewcommand{\arraystretch}{1.19}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + columns + r"@{}}\hline",
        *rows, r"\hline\end{tabular*}\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize " + note + r"\end{minipage}",
        r"\end{table*}", ""])


def fmt(x, highlight=False):
    value = f"{x:.4f}"
    return r"\mathbf{" + value + "}" if highlight else value


def math_cell(value):
    """Keep the numerical cells readable without changing math fonts in other tables."""
    return r"{\normalsize $" + value + "$}"


def interval(r):
    return math_cell(r"%+.4f\ [%.4f,%.4f]" % (r.delta, r.low, r.high))


def load(root):
    def frame(name, keys, length):
        df = pd.read_csv(root / (name + ".csv"))
        if len(df) != length or df.duplicated(keys).any():
            raise ValueError(f"Incomplete or duplicate rows in {name}")
        return df.set_index(keys).sort_index()
    iv = frame("Table_IV", ["group", "feature"], 32)
    iv_gap = frame("IV_model_differences", ["group", "feature", "rule", "model_a", "model_b"], 288)
    v = frame("Table_V", ["group", "metric", "model"], 60)
    v_gap = frame("V_model_differences", ["group", "metric", "model_a", "model_b"], 60)
    folds = frame("Table_V_folds", ["group", "metric", "model", "fold"], 300)
    if set(v.index.get_level_values("metric")) != set(METRICS):
        raise ValueError("Expected four primary Quantus metrics")
    for (g, k, m), r in v.iterrows():
        f = folds.loc[(g, k, m)]
        if ((r.eligible_knees, r.eligible_people) != DIMENSIONS[g] or
                list(f.index) != [1, 2, 3, 4, 5] or f.n.sum() != r.valid_pairs):
            raise ValueError("Unexpected Quantus cohort or fit counts")
        np.testing.assert_allclose([f.value.mean(), f.value.std(ddof=0)], [r["mean"], r.fold_sd],
                                   atol=1e-12, rtol=0)
    for (g, k, method, a, b), r in iv_gap.iterrows():
        values = iv.loc[(g, k)]
        diff = values[SHORT[MODELS.index(a)]+"_"+method] - values[SHORT[MODELS.index(b)]+"_"+method]
        np.testing.assert_allclose(diff, r.delta, atol=1e-12, rtol=0)
    for (g, k, a, b), r in v_gap.iterrows():
        np.testing.assert_allclose(v.loc[(g, k, a), "mean"] - v.loc[(g, k, b), "mean"],
                                   r.delta, atol=1e-12, rtol=0)
    return iv, iv_gap, v, v_gap


def iv_table(iv, gaps, g):
    n, p = DIMENSIONS[g]
    rows = [r"& & \multicolumn{3}{c}{Spearman $\rho$} & \multicolumn{2}{c}{Joint minus Tiulpin 2018}\\",
            r"\cline{3-5}\cline{6-7}", row("Feature", "Knees / people", *MODELS, r"$\Delta\rho$", r"95\% CI")]
    for k in FEATURES:
        if k == "JSN":
            rows.append(section(7, "A. Compartment differences (medial minus lateral)"))
        if k == "OSFL":
            rows.append(section(7, "B. Regional mean attribution and grade (0--3)"))
        r = iv.loc[(g, k)]
        gap = gaps.loc[(g, k, "original", *MODELS[1:])]
        values = [r[s+"_original"] for s in SHORT]
        rows.append(row(k, f"{r.knees} / {r.people}", *[math_cell(fmt(x, x == max(values))) for x in values],
                        math_cell("%+.4f" % gap.delta), math_cell("[%.4f, %.4f]" % (gap.low, gap.high))))
    return table("Positive HiResCAM for predicted KL grades and OARSI scores in reference KL " +
                 g.replace("-", "--") + ".", "anatomy" if g == "2-4" else "anatomy"+g, "lcrrrrc", rows,
                 f"Each model uses its own covered pixels in {n} knees from {p} participants. "
                 "Panel A excludes tied sides by endpoint. Panel B retains zeros and ties. JSN denotes joint space "
                 "narrowing and OS denotes osteophytes. F/T denote femur/tibia and L/M denote lateral/medial. "
                 "Bold marks the highest signed correlation. Intervals are pointwise participant bootstrap intervals.")


def v_table(v, groups):
    rows = [row("Measure", "Valid / total pairs", *MODELS)]
    for g in groups:
        n, p = DIMENSIONS[g]
        title = "All grades" if g == "all" else "Reference KL "+g.replace("-", "--")
        rows.append(section(5, f"{title} ({n:,} knees from {p} participants)"))
        for i, metric in enumerate(METRICS):
            entries = [v.loc[(g, metric, m)] for m in MODELS]
            winner = np.argmax([r["mean"] * (1 if i < 2 else -1) for r in entries])
            arrow = r" $\uparrow$" if i < 2 else r" $\downarrow$"
            cells = [math_cell(fmt(r["mean"], j == winner) + r"\,\pm\," + fmt(r.fold_sd))
                     for j, r in enumerate(entries)]
            rows.append(row(LABELS[i]+arrow, f"{int(entries[0].valid_pairs):,} / {5*n:,}", *cells))
    return table("Quantus evaluation of positive HiResCAM on the OAI test set.",
                 "quantus" if "all" in groups else "quantusgrades", "lcccc", rows,
                 r"Mean $\pm$ population SD of five fit means. Each pair is one knee and one fit. "
                 "All models use the same valid pairs per measure. Lower sensitivity indicates greater stability. "
                 "Lower SSIM indicates more variation across KL targets. Bold follows the direction of the arrow.")


def scales_table(iv, g):
    rows = [r"& \multicolumn{3}{c}{Original} & \multicolumn{3}{c}{Mean} & \multicolumn{3}{c}{Max} \\",
            r"\cline{2-4}\cline{5-7}\cline{8-10}", row("Feature", *(["KL-only", "Joint", "Tiulpin"]*3)), r"\hline"]
    for k in FEATURES:
        if k == "OSFL":
            rows.append(r"\hline")
        r = iv.loc[(g, k)]
        cells = []
        for rule in SCALES:
            values = [r[s+"_"+rule] for s in SHORT]
            cells.extend(math_cell(fmt(x, x == max(values))) for x in values)
        rows.append(row(k, *cells))
    return table("Anatomical correlations by scaling rule in reference KL "+g.replace("-", "--")+".",
                 "scale"+g, "l"+"r"*9, rows,
                 "Original averages five individually peak-scaled maps. Mean and Max divide that average by its "
                 "whole-knee spatial mean or peak, respectively. All rules use native coverage without smoothing.")


def pair_table(iv_gap, v_gap):
    rows = [row("Outcome", "Joint $-$ Tiulpin", "KL-only $-$ Tiulpin", "Joint $-$ KL-only")]
    rows.append(section(4, r"Table IV, original scaling, reference KL 2--4 ($\Delta\rho$)"))
    for k in FEATURES:
        rows.append(row(k, *[interval(iv_gap.loc[("2-4", k, "original", MODELS[a], MODELS[b])])
                             for a, b in PAIRS]))
    for g in ("all", "2-4"):
        rows.append(section(4, "Table V, "+("all grades" if g == "all" else "reference KL 2--4")))
        for i, k in enumerate(METRICS):
            rows.append(row(LABELS[i], *[interval(v_gap.loc[(g, k, MODELS[a], MODELS[b])]) for a, b in PAIRS]))
    return table("Paired differences between explanation measures.", "pairedcam", "lccc", rows,
                 r"Each cell gives the first model minus the second and a pointwise 95\% interval from "
                 "2,000 participant bootstrap samples. No adjustment for multiple comparisons was applied.")


def render(output, frames):
    iv, i_diff, v, v_diff = frames
    t = output / "tables"
    (t / "Table_IV.tex").write_text(iv_table(iv, i_diff, "2-4"))
    (t / "Table_V.tex").write_text(v_table(v, ("all", "2-4")))
    supp = [iv_table(iv, i_diff, g) for g in STRATA[:3]] + [v_table(v, STRATA[:3])]
    supp.extend(scales_table(iv, g) for g in STRATA)
    supp.append(pair_table(i_diff, v_diff))
    for i, body in enumerate(supp, 1):
        (output / f"supplementary/Table_S{i}.tex").write_text(body)
