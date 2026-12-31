"""Expand keyed cells in editable TeX layouts. No inference or statistical estimation."""

import re
from pathlib import Path

from kneeoa.numerics.bundle import require

LAYOUT = Path(__file__).with_name("layout")
TOKEN = re.compile(r"\\StudyCell\{(\w+)\}\{([^{}]+)\}")


def interval_side(ci):
    if ci["low"] > 0:
        return "$>0$"
    if ci["high"] < 0:
        return "$<0$"
    return "incl.~0"


def format_ci(ci, digits, pad=False, signed=True):
    def bound(v):
        return (r"\phantom{-}" if pad and v >= 0 else "") + f"{v:.{digits}f}"

    sep = r",\," if pad else ", "
    delta = ci["delta"]
    center = f"{delta:+.{digits}f}" if signed else f"{delta:.{digits}f}"
    return "$" + center + r"\;[" + bound(ci["low"]) + sep + bound(ci["high"]) + "]$"


def mode_note(modes):
    """Report nonzero modes from the observed grade distributions in Table S3."""
    exceptions = [(ds.upper(), feature.upper(), grade, acc)
                  for (ds, feature), (grade, acc) in modes.items() if grade != 0]
    if not exceptions:
        return ("Grade~0 was the most frequent reference grade for every feature in both cohorts. "
                "Always predicting grade~0 yielded zero QWK.")
    if len(exceptions) == 1:
        ds, feature, grade, acc = exceptions[0]
        return (f"Grade~0 was the most frequent reference grade except for {feature}\n"
                f"on {ds}, where always predicting grade~{grade} yielded {acc:.2f}\\% accuracy.\n"
                "Both constant predictors had zero QWK.")
    details = ", ".join(f"{feature} on {ds} (grade~{grade}, {acc:.2f}\\%)"
                        for ds, feature, grade, acc in exceptions)
    return ("Exceptions to grade~0 as the most frequent reference grade "
            f"(grade and accuracy) were {details}. All constant predictors had zero QWK.")


def display(kind, v):
    if kind == "modeNote":
        return mode_note(v)
    if kind == "n":
        return "NA" if v is None else f"{v:,}"
    if kind == "pair":
        return f"{v[0]:,} / {v[1]:,}"
    if kind == "mode":
        return f"{v[0]} / {v[1]:.2f}"
    if kind == "delta":
        return f"{v:+.2f}"
    if kind == "accuracy":
        return f"{v:.2f}"
    if kind == "side":
        return interval_side(v)
    if kind in ("klCI", "gridCI", "rhoCI", "metricCI"):
        return format_ci(
            v,
            {"rhoCI": 4, "metricCI": 3}.get(kind, 2),
            kind in ("rhoCI", "metricCI"),
            kind != "klCI",
        )
    number = v["value"]
    if kind == "parameters":
        text = f"{int(number):,}"
    else:
        places = {
            "mean": 2,
            "compact": 2,
            "plain": 2,
            "metric": 3,
            "rho": 3,
            "score": 2,
            "kib": 1,
        }[kind]
        text = f"{number:.{places}f}"
        if kind == "rho" and number < 0:
            text = "$" + text + "$"
    if v["best"] and kind != "plain":
        text = r"\textbf{" + text + "}"
    if kind in ("mean", "compact", "metric"):
        gap = r"\kern.45pt\textpm\kern.45pt" if kind == "compact" else r"\,$\pm$\,"
        text += gap + format(v["sd"], ".3f" if kind == "metric" else ".2f")
    return text


def render(values, destination, layout=LAYOUT):
    destination.mkdir(parents=True, exist_ok=False)
    used = set()

    def expand(match):
        kind, key = match.groups()
        used.add(key)
        return display(kind, values[key])

    for template in sorted(layout.glob("Table_*.tex")):
        content = TOKEN.sub(expand, template.read_text(encoding="utf-8"))
        # Preserve explicit spaces at line ends in the author proof across editors.
        content = content.replace(r"\StudySpace{}", " ")
        require(r"\StudyCell" not in content, "Invalid cell in " + template.name)
        (destination / template.name).write_text(content, encoding="utf-8")
    require(used == set(values), f"Unused values: {sorted(set(values) - used)}")
