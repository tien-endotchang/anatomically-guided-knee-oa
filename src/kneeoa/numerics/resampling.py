"""Publication resampling. Leave the original 2,000-draw H14 replay intact."""
import numpy as np
from scipy.stats import spearmanr

from kneeoa.explainability import statistics as legacy
from kneeoa.explainability.statistics import midranks
from .bundle import require

DRAWS = 10_000


def weights(people, seed, draws=DRAWS):
    """First row is the point estimate. Reuse each draw for every model and fit."""
    ids, inverse = np.unique(people, return_inverse=True)
    n = len(ids)
    require(n > 0 and draws > 0, "Empty bootstrap")
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), draws)
    return np.vstack([np.ones(len(people)), counts[:, inverse]])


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
    result = legacy.contrast(a, b)
    require(result["finite_draws"] == DRAWS and np.isfinite(result["delta"]),
            "Incomplete publication bootstrap")
    return result
