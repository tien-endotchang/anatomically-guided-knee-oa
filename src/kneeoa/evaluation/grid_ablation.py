"""Matched OAI patch-placement comparison from the two frozen P0 queues."""
import numpy as np

from kneeoa.methods.ours.p0 import read, sha, verify_files
from .classification import evaluate
from .paired_qwk import bootstrap

# Order is fixed for the two KL outcomes and the six-feature macro contrast.
OUTCOMES = [('kl', 'kl')] + [('kl_oarsi', h) for h in
                            ('kl', 'jsnl', 'jsnm', 'ostl', 'osfl', 'ostm', 'osfm')]
# Grid training inventory, grid test inventory, anatomical test inventory.
LOCK = {
    'kl': ('57aab5bc6ecc9887deba1228120882f33cf8d61b69514ce2c888a009c989dcfb',
           '997f80df89daa5578b9367e98a32fd96692ec124055639c298b37aacfa0aa648',
           'ee78a6d664c1e126ad4fc4fc63c19f27f5ed30b22420d6b6ffd77d6260b9e0f2'),
    'kl_oarsi': ('02c82e762348c1f0d569206847acb12f504abd42eb2451f1249b16056437de6f',
                 'fb7c1f6741e4b641205a52ebef46e34ff3632b7dedd97f5baddbb8093f96a42b',
                 'a97615449fda99f2699e6c15760c81f1b5ca9de1dff5f7d1febdd66c4979763b'),
}


def load_inputs(root, paths, hashes, *, refit=None):
    """The manuscript builder already verified the anatomical P0 training files."""
    reports, targets, predictions = {}, {}, {}
    ids = None
    for task, expected in LOCK.items():
        grid = root / f'P0_{task}_s42' / 'attempt_01' / 'ours' / task
        anatomical = paths['ours/' + task]
        if refit is not None:
            from kneeoa.refits import verified, task_root
            if anatomical != task_root(refit, task).resolve():
                raise ValueError("Mismatched anatomical models")
            verified(root, task, "oai", grid=True)
            verified(refit, task, "oai")
        inventories = [grid/'train', grid/'oai', anatomical/'oai']
        for kind, folder, ref in zip(('train', 'grid', 'anatomical'), inventories, expected, strict=True):
            marker = folder / 'completed.json'
            if refit is not None:
                ref = sha(marker)
            if sha(marker) != ref:
                raise ValueError(f'Incorrect Grid41 comparison inventory for {task}/{kind}')
            files = read(marker)
            if kind != 'train':
                files = files['files']
            verify_files(folder, files)
            prefix = f'grid41/{task}/{kind}/'
            hashes[prefix + 'completed.json'] = ref
            hashes.update({prefix + k: v for k, v in files.items()})
        for group, folder in zip(('grid', 'anatomical'), inventories[1:], strict=True):
            report = evaluate(folder, 'oai', task, check=True)
            reports[task, group] = report
            for f in range(1, 6):
                with np.load(folder / f'test_pred_fold{f}.npz', allow_pickle=False) as z:
                    if ids is None:
                        ids = z['ids']
                    if not np.array_equal(ids, z['ids']):
                        raise ValueError('Unpaired Grid41 test rows')
                    for h in report['summary']:
                        y = z['true_' + h]
                        if not np.array_equal(targets.setdefault(h, y), y):
                            raise ValueError('Different reference grades or masks')
                        predictions.setdefault((task, h, group), []).append(z['pred_' + h])
    return np.array([k[:-2] for k in ids]), targets, predictions, reports


def joint_draws(people, outcomes, draws, seed):
    """Share participant draws across outcomes with different missing-label masks."""
    subjects, index = np.unique(people, return_inverse=True)
    columns = []
    for y, p in outcomes:
        valid = y != -999
        y = np.where(valid, y, 0.).astype(float)
        p = p.astype(float) * valid
        columns.extend([valid, y, y*y, *p, *(p*p), *((p-y)**2)])
    stats = np.stack([np.bincount(index, weights=v) for v in columns], axis=1)
    rng = np.random.default_rng(seed)
    result = []
    for start in range(0, draws, 128):
        ids = rng.integers(len(subjects), size=(min(128, draws-start), len(subjects)))
        weights = np.stack([np.bincount(row, minlength=len(subjects)) for row in ids])
        # Count, two true moments, ten predictions and their squares and squared errors.
        b = (weights @ stats).reshape(len(ids), len(outcomes), 33)
        n, sy, yy = (b[:, :, i, None] for i in range(3))
        sp, pp, error = np.split(b[:, :, 3:], 3, axis=2)
        if (n <= 0).any():
            raise ValueError('Empty resampled outcome')
        den = yy + pp - 2 * (sy/n) * sp
        if (den <= 0).any():
            raise ValueError('Undefined resampled QWK')
        result.append((1 - error/den).reshape(len(ids), len(outcomes), 2, 5).mean(axis=3))
    return np.vstack(result)


def analyze(root, paths, hashes, draws=10000, seed=20261216, *, refit=None):
    people, labels, preds, reports = load_inputs(root, paths, hashes, refit=refit)
    outcomes, rows, folds, recall = [], [], [], []
    for task, h in OUTCOMES:
        y = labels[h]
        valid = y != -999
        p = np.vstack([preds[task, h, k] for k in ('grid', 'anatomical')]).astype(float)
        outcomes.append((y, p))
        low, high = bootstrap(people[valid], y[valid].astype(float), p[:, valid], draws, seed)
        row = dict(task=task, head=h, n=int(valid.sum()), participants=len(set(people[valid])))
        scores = []
        for i, group in enumerate(('grid', 'anatomical')):
            report = reports[task, group]
            for metric, stats in report['summary'][h].items():
                for key, value in stats.items():
                    row[f'{group}_{metric}_{key}'] = value * 100
            values = [f[h] for f in report['folds']]
            scores.append([100*v['kappa'] for v in values])
            for f, v in enumerate(values, 1):
                folds.append([task, h, group, f, v['n'], *[100*v[k] for k in ('acc','f1','kappa')]])
            if h == 'kl':
                x = p[i*5:i*5+5]
                error = np.abs(x-y)
                rec = [(x[:, y == k] == k).mean()*100 for k in range(5)]
                recall.append([task, group, *rec, error.mean(), (error >= 2).mean()*100])
        delta = np.subtract(scores[1], scores[0])
        loo = (delta.sum()-delta)/4
        row.update(delta=delta.mean(), low=100*low, high=100*high, wins=int(sum(delta > 0)),
                   loo_min=loo.min(), loo_max=loo.max())
        row.update({f'fold{i}': v for i, v in enumerate(delta, 1)})
        rows.append(row)
    samples = joint_draws(people, outcomes, draws, seed) * 100
    diff = samples[:, :, 1] - samples[:, :, 0]
    means = np.array([row['delta'] for row in rows])
    se = diff.std(axis=0, ddof=1)
    if not np.all(se > 0):
        raise ValueError('Degenerate outcome contrast')
    critical = np.quantile(np.max(np.abs((diff-means)/se), axis=1), .95)
    for row, margin in zip(rows, critical*se, strict=True):
        row.update(sim_low=row['delta']-margin, sim_high=row['delta']+margin)
    extra = []
    for name, estimate, vals in [
            ('OARSI macro', means[2:].mean(), diff[:, 2:].mean(axis=1)),
            ('interaction', means[1]-means[0], diff[:, 1]-diff[:, 0])]:
        extra.append([name, estimate, *np.quantile(vals, [.025, .975])])
    return rows, folds, recall, extra
