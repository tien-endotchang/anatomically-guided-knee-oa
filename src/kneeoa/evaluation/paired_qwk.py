"""Paired Ours QWK differences on a fixed test cohort."""
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel


def paired_predictions(root: Path, dataset):
    """Align every task and fold by knee ID, independent of archive order."""
    reference = None
    rows = []
    for task in ('kl', 'kl_oarsi'):
        for fold in range(1, 6):
            with np.load(root / task / dataset / f'test_pred_fold{fold}.npz') as z:
                order = z['ids'].argsort()
                ids, labels, pred = (z[k][order] for k in ('ids', 'true_kl', 'pred_kl'))
            if reference is None:
                reference = ids, labels
            if not np.array_equal(reference[0], ids) or not np.array_equal(reference[1], labels):
                raise ValueError('Unpaired knee IDs or KL grades')
            rows.append(pred)
    if any(not k.endswith(('_R', '_L')) for k in ids):
        raise ValueError('Cannot identify participant from knee ID')
    return np.array([k[:-2] for k in ids]), labels, np.stack(rows)


def bootstrap(people, y, predictions, draws, seed):
    """Resample participants jointly across knees, tasks and fitted folds.

    Quadratic kappa = 1 - observed squared error / independent marginal error.
    Aggregate sufficient statistics per participant before resampling.
    """
    keys, group = np.unique(people, return_inverse=True)
    columns = [np.ones(len(y)), y, y**2, *predictions, *predictions**2, *(predictions-y)**2]
    stats = np.stack([np.bincount(group, weights=v) for v in columns], axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 128):
        idx = rng.integers(len(keys), size=(min(128, draws-start), len(keys)))
        weights = np.stack([np.bincount(i, minlength=len(keys)) for i in idx])
        moments = weights @ stats
        n, sy, sy2 = moments[:, :3].T
        sp, sp2, sse = np.split(moments[:, 3:], 3, axis=1)
        den = sy2[:, None] + sp2 - 2 * (sy/n)[:, None] * sp
        if (den <= 0).any():
            raise ValueError('Undefined bootstrap kappa')
        kl, joint = np.split(1 - sse/den, 2, axis=1)
        samples.extend((joint-kl).mean(axis=1))
    return np.quantile(samples, [.025, .975])


def compare(ours, dataset, reports, draws, seed):
    people, y, predictions = paired_predictions(ours, dataset)
    scores = np.array([[f['kl']['kappa'] for f in reports['ours/'+task][dataset]['folds']]
                       for task in ('kl', 'kl_oarsi')])
    delta = scores[1] - scores[0]
    if np.ptp(delta) == 0:
        t, p = None, None
    else:
        t, p = ttest_rel(scores[1], scores[0])
    low, high = bootstrap(people, y.astype(float), predictions.astype(float), draws, seed)
    return dict(dataset=dataset, participants=len(np.unique(people)), knees=len(y),
                mean_delta=delta.mean(), ci_low=low, ci_high=high, t=t, p=p,
                draws=draws, seed=seed), list(zip(*scores, delta))
