"""Native coverage only. Quantitative maps never pass through display processing."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .geometry import REGIONS, outcomes, sample_grid
from .statistics import PAIRS, contrast, correlations, groups
from .workflow import MODELS, SCALES, width

REGION_ORDER = (5, 2, 4, 3, 1, 0)
SHORT = ("KL", "Joint", "Tiulpin")


def grid(data, maps, i):
    patches = np.concatenate([arr[i] for arr in maps[:2]])
    meta = data["metadata"][i]
    return sample_grid(data["ids"][i], data["points"][i], width(meta), meta,
                       patches, maps[2][i])


def native_scores(projected):
    """Eight regions x three models x three post-ensemble scaling rules."""
    _, _, _, _, medial, regional, ours, theirs, mil, ti = projected
    masks = np.vstack([medial, ~medial, regional])
    summaries = []
    for support, pixels in ((ours, mil), (theirs, ti)):
        folds = pixels.reshape(len(pixels), -1, 5)
        np.testing.assert_allclose(folds.max(0), 1, atol=1e-12, rtol=0)
        heat = folds.mean(-1)
        sub = masks[:, support]
        if not sub.any(1).all():
            raise ValueError("Empty anatomical region")
        raw = np.stack([heat[m].mean(0) for m in sub])
        # Include covered zero-valued pixels once. Use the same denominator on both sides.
        summaries.append(np.stack([raw, raw / heat.mean(0), raw / heat.max(0)], axis=2))
    return np.concatenate(summaries, axis=1)


def calculate(data, maps, output):
    indices = np.flatnonzero(data["grade"] >= 2)
    grades, people, aux = (data[k][indices] for k in ("grade", "person", "aux"))
    with ThreadPoolExecutor(2) as pool:
        scores = np.stack(list(pool.map(lambda i: native_scores(grid(data, maps, i)), indices)))
    if scores.shape != (786, 8, 3, 3) or not np.isfinite(scores).all():
        raise ValueError("Invalid anatomical projection")
    np.savez(output / "private/anatomy.npz", ids=data["ids"][indices], scores=scores)
    endpoints = list(outcomes(grades, aux))
    endpoints += [(name, y, y != -999) for name, y in zip(REGIONS, aux[:, REGION_ORDER].T)]
    table, comparisons, scaling = [], [], []
    for group, take in groups(grades).items():
        for j, (feature, y, valid) in enumerate(endpoints):
            use = take & valid
            key = dict(group=group, panel="compartment" if j < 2 else "regional", feature=feature,
                       knees=use.sum(), people=len(set(people[use])))
            raw = scores[:, 0] - scores[:, 1] if j < 2 else scores[:, j]
            estimates = correlations(raw[use].reshape(use.sum(), 9).T, y[use], people[use])
            rho = np.stack(list(estimates)).reshape(3, 3, -1)
            row = key.copy()
            for s, rule in enumerate(SCALES):
                for i, short in enumerate(SHORT):
                    row[f"{short}_{rule}"] = rho[i, s, 0]
                for a, b in PAIRS:
                    comparisons.append(dict(**key, rule=rule, model_a=MODELS[a], model_b=MODELS[b],
                                            **contrast(rho[a, s], rho[b, s])))
            table.append(row)
            for i, model in enumerate(MODELS):
                for a, b in ((1, 0), (2, 0), (1, 2)):
                    scaling.append(dict(**key, model=model, contrast=f"{SCALES[a]}-{SCALES[b]}",
                                        **contrast(rho[i, a], rho[i, b])))
        print("Table IV", group, flush=True)
    for name, rows in (("Table_IV", table), ("IV_model_differences", comparisons),
                       ("IV_scaling", scaling)):
        pd.DataFrame(rows).to_csv(output / "statistics" / (name + ".csv"), index=False)
