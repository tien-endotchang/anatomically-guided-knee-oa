"""Verify every fitted target and score block before producing Table V."""
import numpy as np
import pandas as pd

from .sampling import METRICS, batch_size

from .perturb import identity
from .statistics import PAIRS, contrast, groups, weights
from .workflow import FOLDS, MODELS, TASKS, verify_block


def collect(private, key, ids, device):
    scores = np.empty((len(ids), 5, 3, len(METRICS)))
    audit = []
    for f in FOLDS:
        clean = private / f"clean{f}.npz"
        fingerprint = verify_block(clean, [key, f])
        with np.load(clean) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            for j, task in enumerate(TASKS):
                targets = z[task + "_logits"].argmax(1)
                batch = batch_size(task)
                swaps, above, maximum, relative = 0, 0, 0., 0.
                for i, first in enumerate(range(0, len(ids), batch)):
                    path = private / "perturbations" / f"{task}_{f}_{i:03}.npz"
                    binding = identity(key, fingerprint, device, task, f, i)
                    verify_block(path, binding)
                    sl = slice(first, first + batch)
                    with np.load(path) as block:
                        np.testing.assert_array_equal(ids[sl], block["ids"])
                        np.testing.assert_array_equal(targets[sl], block["target"])
                        if block["scores"].shape != scores[sl, f-1, j].shape:
                            raise ValueError("Incomplete Quantus block")
                        scores[sl, f-1, j] = block["scores"]
                        swaps += int((block["local_class"] != targets[sl]).sum())
                        maximum = max(maximum, float(block["cam_error"].max()))
                        above += int((block["cam_error"] > .02).sum())
                        relative = max(relative, float(block["relative_error"].max()))
                audit.append(dict(fold=f, model=MODELS[j], matched_targets=len(ids),
                                  backend_class_changes=swaps, maximum_map_error=maximum,
                                  maximum_relative_l2=relative, maps_over_002=above))
    return scores, audit


def summarize(scores, data):
    results, folds, contrasts = [], [], []
    for group, take in {"all": data["grade"] >= 0, **groups(data["grade"])}.items():
        people = data["person"][take]
        w = weights(people, 20261217)
        for m, metric in enumerate(METRICS):
            values = scores[take, :, :, m]
            valid = np.isfinite(values).all(-1)
            if not valid.any(axis=0).all():
                raise ValueError(f"No valid knee pairs for {metric} in a fold")
            key = dict(group=group, metric=metric, eligible_knees=len(people),
                       eligible_people=len(set(people)), all_pairs=valid.size,
                       valid_pairs=valid.sum(), valid_knees=valid.any(1).sum(),
                       valid_people=len(set(people[valid.any(1)])))
            reps = []
            for f in range(5):
                keep = valid[:, f]
                mass = w[:, keep]
                with np.errstate(invalid="ignore"):
                    reps.append((mass @ values[keep, f]) / mass.sum(1, keepdims=True))
                for j, model in enumerate(MODELS):
                    folds.append(dict(group=group, metric=metric, model=model, fold=f+1,
                                      n=keep.sum(), value=reps[-1][0, j]))
            # Each fit has equal weight even if the number of finite observations differs.
            boot = np.mean(reps, axis=0)
            sd = np.stack(reps)[:, 0].std(0, ddof=0)
            for j, model in enumerate(MODELS):
                results.append(dict(**key, model=model, mean=boot[0, j], fold_sd=sd[j]))
            for a, b in PAIRS:
                contrasts.append(dict(**key, model_a=MODELS[a], model_b=MODELS[b],
                                      **contrast(boot[:, a], boot[:, b])))
    return results, folds, contrasts


def calculate(data, output, key, device):
    scores, audit = collect(output / "private", key, data["ids"], device)
    results, folds, comparisons = summarize(scores, data)
    for name, rows in (("Table_V", results), ("Table_V_folds", folds),
                       ("V_model_differences", comparisons), ("V_targets", audit)):
        pd.DataFrame(rows).to_csv(output / "statistics" / (name + ".csv"), index=False)
