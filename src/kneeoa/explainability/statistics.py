"""Conditional pointwise intervals. Resample people, keeping their knees and fits together."""
import numpy as np
from scipy.stats import spearmanr

DRAWS = 2000
PAIRS = ((1, 2), (0, 2), (1, 0))


def groups(grades):
    return {"2-4": grades >= 2, **{str(g): grades == g for g in (2, 3, 4)}}


def weights(people, seed):
    ids, inverse = np.unique(people, return_inverse=True)
    n = len(ids)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), DRAWS)
    return np.vstack([np.ones(len(people)), counts[:, inverse]])


def midranks(x, w):
    """Centered weighted midranks, identical to replicating rows with multiplicity w."""
    order = np.argsort(x)
    breaks = np.flatnonzero(np.r_[True, np.diff(x[order]) != 0])
    mass = np.add.reduceat(w.T[order], breaks, axis=0)
    centered = mass.cumsum(0) - 0.5 * mass - 0.5 * mass.sum(0)
    expanded = np.repeat(centered, np.diff(np.r_[breaks, len(x)]), axis=0)
    return expanded[np.argsort(order)].T


def correlations(features, grades, people):
    w = weights(people, 20261225)
    b = midranks(grades, w)
    wb = w * b
    den = (wb * b).sum(1)
    for x in features:
        a = midranks(x, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = (a * wb).sum(1) / np.sqrt((w * a * a).sum(1) * den)
        np.testing.assert_allclose(rho[0], spearmanr(x, grades).statistic, atol=1e-12, rtol=0)
        yield rho


def contrast(a, b):
    difference = a - b
    draws = difference[1:]
    good = draws[np.isfinite(draws)]
    lo, hi = np.quantile(good, [0.025, 0.975]) if len(good) >= 1950 else (np.nan, np.nan)
    return dict(delta=difference[0], low=lo, high=hi, finite_draws=len(good))
