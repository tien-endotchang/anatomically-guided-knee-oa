"""Canonical 310px input and the official SOLT training operations."""

import random

import cv2
import numpy as np
import torch
from solt import transforms as T
from solt.core import Stream
from solt.data import DataContainer
from torch.utils.data import DataLoader, Dataset

from .roi import center_crop


def augmentation():
    return Stream(
        [
            # Identity stages at 310 preserve the SOLT random draw sequence.
            T.PadTransform(pad_to=(310, 310)),
            T.CropTransform(crop_size=(310, 310), crop_mode="c"),
            T.ResizeTransform((310, 310)),
            T.ImageAdditiveGaussianNoise(p=0.5, gain_range=0.3),
            T.RandomRotate(p=1, rotation_range=(-10, 10)),
            T.CropTransform(crop_size=(300, 300), crop_mode="r"),
            T.ImageGammaCorrection(p=0.5, gamma_range=(0.5, 1.5)),
        ]
    )


def tensor(roi, transform=None):
    crop = center_crop(roi)
    if transform is None:
        image = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    else:
        image = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        image = transform(DataContainer((image,), "I")).data[0]
    return torch.from_numpy(image).permute(2, 0, 1).contiguous().float().div_(255)


class Knees(Dataset):
    def __init__(self, directory, keys, labels, stats=None, train=False):
        self.directory, self.keys, self.labels = directory, keys, labels
        self.transform = augmentation() if train else None
        self.stats = (
            None
            if stats is None
            else torch.tensor(stats, dtype=torch.float32)[:, :, None, None]
        )

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        key = self.keys[i]
        roi = cv2.imread(
            str(self.directory / "roi" / f"{key}.png"), cv2.IMREAD_UNCHANGED
        )
        x = tensor(roi, self.transform)
        if self.stats is not None:
            mean, std = self.stats
            x.sub_(mean).div_(std)
        return x, torch.tensor(self.labels[key], dtype=torch.long)


def statistics(directory, keys, labels):
    # Isolated serial pass so worker counts cannot change the cached normalization.
    state = random.getstate()
    random.seed(42)
    batches = []
    try:
        ds = Knees(directory, keys, labels, train=True)
        for x, _ in DataLoader(
            ds, batch_size=32, generator=torch.Generator().manual_seed(42)
        ):
            batches.append(
                [
                    [op(x[:, j]).item() for j in range(3)]
                    for op in (torch.mean, torch.std)
                ]
            )
    finally:
        random.setstate(state)
    result = np.mean(batches, axis=0, dtype=np.float64).astype(np.float32)
    if not np.isfinite(result).all() or np.any(result[1] <= 0):
        raise ValueError("Invalid normalization")
    return result.tolist()
