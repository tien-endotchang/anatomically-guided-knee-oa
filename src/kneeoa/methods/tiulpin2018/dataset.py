"""Training-fold bootstrap and paired knee inputs for Tiulpin 2018."""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .roi import patch_pair


class Knees(Dataset):
    def __init__(self, directory, ids, labels, stats=(0., 1.), *, augment=False):
        self.directory = directory
        self.ids = ids
        self.labels = labels
        self.mean, self.std = stats
        if not np.isfinite(stats).all() or self.std <= 0:
            raise ValueError('Invalid training fold statistics')
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        path = self.directory / 'roi' / f'{key}.png'
        roi = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if roi is None:
            raise OSError(path)
        # PyTorch seeds Python random separately in each loader worker.
        pair = patch_pair(roi, random if self.augment else None)
        x = torch.from_numpy(pair).float().div_(255).sub_(self.mean).div_(self.std)
        return x, self.labels[key]


def bootstrap(ids, labels, multiplier, seed, *, shuffle=False):
    rng = np.random.RandomState(seed)
    count = len(ids) // 5 * multiplier
    pool = []
    for grade in range(5):
        group = [key for key in ids if labels[key] == grade]
        if not group:
            raise ValueError(f'No training knees for KL {grade}')
        pool.extend(rng.choice(group, count, replace=True).tolist())
    if shuffle:
        rng.shuffle(pool)
    return pool


def statistics(loader):
    # DeepKnee train.py reads entry[0] twice and averages batch statistics.
    moments = [(float(x[:, 0].mean()), float(x[:, 0].std())) for x, _ in loader]
    return np.mean(moments, axis=0).tolist()


class LimitedSampler:
    def __init__(self, size, count):
        if count > size:
            raise ValueError('Bootstrap pool too small for requested update count')
        self.size = size
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        return iter(torch.randperm(self.size)[:self.count].tolist())
