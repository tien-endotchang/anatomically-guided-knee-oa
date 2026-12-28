"""Preserve the original random streams across the two model batch sizes."""
import numpy as np

METRICS = ("sparseness", "faithfulness", "avg_sensitivity", "random_logit_ssim")
BAG_BATCH = 15
PAIR_BATCH = 64


def batch_size(task):
    return PAIR_BATCH if task == 'tiulpin' else BAG_BATCH


def random_batches(seed, block, n, total, draw):
    """Yield original 15-row RandomState draws for the requested D2 slice.

    A boundary group must draw all its rows on every iteration, even when
    some belong to another inference batch. This also allows random access
    after a restart. The tail uses the true cohort remainder.
    """
    width = BAG_BATCH
    start = block * (PAIR_BATCH if total is not None else width)
    stop = start + n
    groups = []
    for g in range(start // width, (stop - 1) // width + 1):
        base = g * width
        length = min(width, (stop if total is None else total) - base)
        groups.append((np.random.RandomState(seed + 1000*g), length,
                       slice(max(0, start-base), min(length, stop-base))))
    while True:
        pieces = [draw(rng, length)[sl] for rng, length, sl in groups]
        yield pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
