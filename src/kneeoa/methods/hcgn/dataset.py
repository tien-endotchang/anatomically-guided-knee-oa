"""384 px ROI datasets for the HCGN baseline.

Reads the cache written by kneeoa.methods.hcgn.preprocessing and takes fold
membership only from the shared QC v2 protocol (kneeoa.data.cv_protocol).
"""
import json

import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from kneeoa.data.cv_protocol import fold_ids, load_protocol

from .roi import ROI_SIZE, check_roi

FRAME_SIZE = (ROI_SIZE, ROI_SIZE)
# Pixel mean and SD hard-coded in the authors' train.py, applied to all 3 channels.
NORMALIZE = T.Normalize(mean=[0.66133188] * 3, std=[0.21229856] * 3)

# Operations, parameters and order from ddw2AIGROUP2CQUPT/HCGN train.py (32bc886).
# The paper also mentions a vertical flip, which the code does not use.
# Resize does nothing on the 384 px cache; it is kept to match the authors' pipeline.
TRAIN_TRANSFORM = T.Compose([
    T.ColorJitter(brightness=.33, saturation=.33),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(degrees=(-10, 10), scale=(0.9, 1.10)),
    T.Resize(FRAME_SIZE),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    NORMALIZE,
])

EVAL_TRANSFORM = T.Compose([
    T.Resize(FRAME_SIZE),
    T.Grayscale(num_output_channels=3),
    T.ToTensor(),
    NORMALIZE,
])


class Knees(Dataset):
    """One unflipped 384 px knee ROI per ID, as a 3-channel PIL image.

    Returns (x, y) or, with with_ids=True, (x, y, knee_id) so inference keeps
    each ID next to its own prediction.
    """

    def __init__(self, directory, keys, labels, transform=EVAL_TRANSFORM, *, with_ids=False):
        self.directory = directory
        self.keys = tuple(keys)
        self.labels = labels
        self.transform = transform
        self.with_ids = with_ids
        missing = [k for k in self.keys if not (directory / "roi" / f"{k}.png").is_file()]
        if missing or len(set(self.keys)) != len(self.keys):
            raise ValueError(f"{len(missing)} missing ROIs or duplicate IDs in {directory}")
        if any(self.labels[k] not in range(5) for k in self.keys):
            raise ValueError("Invalid KL labels")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        key = self.keys[i]
        roi = check_roi(cv2.imread(str(self.directory / "roi" / f"{key}.png"), cv2.IMREAD_UNCHANGED))
        x = self.transform(Image.fromarray(roi, mode="L").convert("RGB"))
        y = torch.tensor(self.labels[key], dtype=torch.long)
        return (x, y, key) if self.with_ids else (x, y)


def manifest_labels(directory):
    rows = json.loads((directory / "manifest.json").read_text())
    return {k: row["kl"] for k, row in rows.items()}


def cache_ids(directory, ids, labels):
    """IDs to use from a cache. A --sample cache keeps only the knees it holds."""
    cached = manifest_labels(directory)
    if json.loads((directory / "summary.json").read_text())["sample"]:
        if not cached or any(labels.get(k) != v for k, v in cached.items()):
            raise ValueError("Sample ROI cache disagrees with the reference labels")
        return [k for k in ids if k in cached]
    if cached != labels:
        raise ValueError("ROI cache IDs or KL grades differ from the reference cohort")
    return list(ids)


def fold_datasets(directory, fold, protocol=None):
    """OAI train/validation datasets for fold 1-5 from the shared frozen split."""
    protocol = protocol or load_protocol()
    labels = dict(protocol["ordered_eligible"])
    train_ids, val_ids, _ = fold_ids(protocol, fold)
    return (Knees(directory, cache_ids(directory, train_ids, labels), labels, TRAIN_TRANSFORM),
            Knees(directory, cache_ids(directory, val_ids, labels), labels, EVAL_TRANSFORM))


def test_dataset(directory, dataset, protocol=None):
    """Full OAI test (1,794 knees) or MOST (5,376 knees), with IDs."""
    if dataset == "oai":
        protocol = protocol or load_protocol()
        labels = dict(protocol["ordered_eligible"])
        keys = cache_ids(directory, protocol["test_ids"], labels)
    elif dataset == "most":
        labels = manifest_labels(directory)
        keys = sorted(labels)
    else:
        raise ValueError(dataset)
    return Knees(directory, keys, labels, EVAL_TRANSFORM, with_ids=True)
