"""Replay the four primary measures from verified perturbation blocks."""
import numpy as np

from kneeoa.explainability import quantus, statistics, workflow
from kneeoa.explainability.sampling import METRICS
from .bundle import require, scalar_rows
from .cache import inputs
from .resampling import DRAWS, contrast, weights


def validity(scores, grades):
    require(scores.shape == (len(grades), 5, 3, len(METRICS)), "Unexpected score shape")
    which = METRICS.index("faithfulness")
    finite = np.isfinite(scores)
    require(np.delete(finite, which, axis=3).all(), "Missing non-faithfulness measure")
    require(not np.isinf(scores).any(), "Infinite scores are invalid")
    available = finite[:, :, :, which]
    paired = available.all(axis=2)
    counts = paired.sum(1)
    return dict(per_fit=paired.sum(0).tolist(), missing_by_model=(~available).sum((0, 1)).tolist(),
                missing_by_KL=[int((~paired[grades == g]).sum()) for g in range(5)],
                number_of_valid_fits=np.bincount(counts, minlength=6).tolist(),
                valid=int(paired.sum()), unique_knees_with_data=int(paired.any(1).sum()),
                invalid=int((~paired).sum()))


def summarize(scores, data):
    """Keep common valid knees within a fit, then give the five fits equal weight."""
    results, folds, comparisons = [], [], []
    for group, take in {"all": data["grade"] >= 0, **statistics.groups(data["grade"])}.items():
        people = data["person"][take]
        w = weights(people, 20261217)
        for m, metric in enumerate(METRICS):
            values = scores[take, :, :, m]
            valid = np.isfinite(values).all(-1)
            key = dict(group=group, metric=metric, eligible_knees=len(people),
                       eligible_people=len(set(people)), all_pairs=valid.size,
                       valid_pairs=valid.sum(), valid_knees=valid.any(1).sum(),
                       valid_people=len(set(people[valid.any(1)])))
            reps = []
            for f, keep in enumerate(valid.T):
                mass = w[:, keep]
                total = mass.sum(1, keepdims=True)
                require((total > 0).all(), "Empty per-fit Quantus draw")
                reps.append((mass @ values[keep, f]) / total)
                for model, value in zip(workflow.MODELS, reps[-1][0], strict=True):
                    folds.append(dict(group=group, metric=metric, model=model, fold=f+1,
                                      n=keep.sum(), value=value))
            boot = np.mean(reps, axis=0)
            sd = np.stack(reps)[:, 0].std(0, ddof=0)
            for j, model in enumerate(workflow.MODELS):
                results.append(dict(**key, model=model, mean=boot[0, j], fold_sd=sd[j]))
            for a, b in statistics.PAIRS:
                comparisons.append(dict(**key, model_a=workflow.MODELS[a], model_b=workflow.MODELS[b],
                                        **contrast(boot[:, a], boot[:, b])))
    return results, folds, comparisons


def run(config, out):
    private, data, key, device = inputs(config, out, "quantus")
    scores, audit = quantus.collect(private, key, data["ids"], device)
    valid = validity(scores, data["grade"])
    results, folds, comparisons = summarize(scores, data)
    require(len(results) == 60 and len(folds) == 300 and len(audit) == 15, "Incomplete scores")
    out.write("quantus_summary", results)
    out.write("quantus_folds", folds)
    out.write("quantus_contrasts", comparisons)
    out.write("quantus_targets", audit)
    out.write("quantus_validity", scalar_rows(valid))
    out.settings.update(seed=20261217, draws=DRAWS, backend=device, metrics=METRICS,
                        affected_knees=len(scores) - valid["number_of_valid_fits"][5],
                        undefined="constant removed mass or constant probability drop",
                        per_fit_index="0 to 4 correspond to fits 1 to 5")
