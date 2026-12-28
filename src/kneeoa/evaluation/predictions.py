"""Validate the interchange format before scoring any predictions."""
import numpy as np

from .cohorts import HEADS, verify


def read_fold(path, dataset, task):
    heads = HEADS if (dataset, task) == ('oai', 'kl_oarsi') else ('kl',)
    with np.load(path, allow_pickle=False) as data:
        expected = {'ids'} | {f'{field}_{head}' for field in ('true', 'pred', 'prob') for head in heads}
        if set(data.files) != expected:
            raise ValueError(f'{path}: unexpected fields {set(data.files) ^ expected}')
        ids = data['ids']
        if ids.ndim != 1 or ids.dtype.kind != 'U' or len(set(ids)) != len(ids):
            raise ValueError(f'{path}: expected unique Unicode knee IDs')
        result = {}
        for head in heads:
            y, pred, prob = (data[f'{field}_{head}'] for field in ('true', 'pred', 'prob'))
            classes = 5 if head == 'kl' else 4
            if any(a.shape != ids.shape or a.dtype.kind not in 'iu' for a in (y, pred)):
                raise ValueError(f'{path}: invalid {head} grade vectors')
            verify(dataset, head, ids, y)
            if (prob.shape != (len(ids), classes) or prob.dtype.kind != 'f'
                    or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1))
                    or not np.allclose(prob.sum(axis=1), 1, atol=1e-5, rtol=0)
                    or not np.array_equal(pred, prob.argmax(axis=1))):
                raise ValueError(f'{path}: invalid {head} probabilities or predictions')
            valid = y != -999
            result[head] = (y[valid], pred[valid])
        return result
