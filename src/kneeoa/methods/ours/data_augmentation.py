"""Patch augmentation for all patches of one knee at once.

Brightness, contrast and 8-bit gamma follow the per-patch PIL code of
(c) Aleksei Tiulpin, University of Oulu, 2017. Every patch keeps its own random
factors, drawn in the original order, so a given seed yields the same pixels.
PIL rounding depends on the CPU, so a rare pixel can differ by one grey level.
tests/test_ours.py compares the two versions.
"""
import random

import numpy as np
import torch


def blend(base, img, factor):
    """PIL Image.blend on 8-bit values."""
    return np.clip(base + factor * (img - base), 0, 255).astype(np.uint8).astype(np.float32)


def augment(img, brightness, contrast, gamma):
    """img: 8-bit values as float32, (patches, pixels). Factors: one per patch."""
    img = blend(np.float32(0), img, brightness)
    mean = np.floor(img.mean(axis=1, keepdims=True, dtype=np.float64) + 0.5).astype(np.float32)
    img = blend(mean, img, contrast)
    return ((img.astype(np.float64) / 255.) ** gamma * 255).astype(np.uint8)


class PatchTransform:
    """(patches, 1, H, W) tensor in [0, 1] -> augmented, 8-bit quantized, normalized tensor."""
    def __init__(self, mean, std, train):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
        self.train = train

    def __call__(self, patches):
        img = patches.mul(255).byte()
        if self.train:
            factors = np.array([(random.uniform(0.7, 1.3), random.uniform(0.7, 1.3),
                                 random.random() * 2.5 + 0.5) for _ in range(len(img))])
            brightness, contrast = factors[:, :2].astype(np.float32).T[:, :, None]
            flat = img.numpy().reshape(len(img), -1).astype(np.float32)
            img = torch.from_numpy(augment(flat, brightness, contrast, factors[:, 2:])).view(img.shape)
        return img.float().div(255).sub(self.mean).div(self.std)
