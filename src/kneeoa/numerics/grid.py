"""Paired placement contrasts, independent of the old S9 and TeX builder."""
from kneeoa.evaluation.grid_ablation import analyze
from kneeoa.refits import verify_model
from .bundle import require


def run(config, out):
    paths = config["models"]
    for task in ("kl", "kl_oarsi"):
        verify_model(config, task, "oai")
    # The manifest stores the refit identity. Analysis needs the training directory.
    draws, seed = 10_000, 20261216
    out.settings.update(draws=draws, seed=seed)
    rows, folds, recall, contrasts = analyze(
        config["grid41"], paths, out.sources, draws=draws, seed=seed, refit=config.get("refit")
    )
    require(len(rows) == 8 and len(folds) == 80 and len(recall) == 4, "Incomplete Grid41 run")
    out.write("grid_comparison", rows)
    out.write("grid_contrasts", (dict(zip(("contrast", "delta", "low", "high"), r, strict=True))
                                 for r in contrasts))
