import h5py
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from .data_augmentation import PatchTransform


def create_transforms(mean, std):
    return PatchTransform(mean, std, train=True), PatchTransform(mean, std, train=False)


def calculate_mean_std(h5_file, sample_groups, save_path, DEFAULT_MAX_PIXEL_VALUE):
    num_channels = 1
    channel_sum = np.zeros(num_channels)
    channel_sum_sq = np.zeros(num_channels)
    total_pixel_count = 0

    with h5py.File(h5_file, 'r') as hf:
        for group_name in tqdm(sample_groups, desc="Calculating Mean/Std"):
            patches = hf[group_name]['patches'][:]
            if patches.size == 0:
                continue
            patches = patches.astype(np.float64) / DEFAULT_MAX_PIXEL_VALUE
            num_patches, H, W, _ = patches.shape
            current_pixels = num_patches * H * W
            total_pixel_count += current_pixels
            channel_sum += np.sum(patches, axis=(0, 1, 2))
            channel_sum_sq += np.sum(patches ** 2, axis=(0, 1, 2))

    mean = channel_sum / total_pixel_count
    variance = (channel_sum_sq / total_pixel_count) - mean ** 2
    std = np.sqrt(np.maximum(variance, 1e-7))
    np.save(save_path, [mean, std])
    return mean, std


def compute_metrics(labels, preds):
    return {
        task: {
            "acc": accuracy_score(y, preds[task]),
            "f1": f1_score(y, preds[task], average='weighted', zero_division=0),
            "kappa": cohen_kappa_score(y, preds[task], weights="quadratic")
        } for task, y in labels.items()
    }


def compute_class_weights(counts, device):
    weights = 1.0 / (counts + 1e-6)  # Add epsilon
    weights = weights / np.sum(weights) * len(counts)  # Normalize to num_classes
    return torch.tensor(weights, dtype=torch.float).to(device)
