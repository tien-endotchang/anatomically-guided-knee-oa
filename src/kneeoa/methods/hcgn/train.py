"""HCGN model, study settings and one training/validation epoch.

The five-fold loop is in train_k_fold.py, as in kneeoa.methods.ours.
"""

import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import torch

from kneeoa.evaluation.classification import score

from .model import HCGN_CONVNEXT_TINY
from .roi import ROI_SIZE

SEED = 42
# HCGN CN-Ti 384, the best setting in the paper, with the README's graph settings.
ARCH = dict(model="HCGN_CONVNEXT_TINY", img_size=ROI_SIZE, k=1, heads=1,
            use_stochastic=False, epsilon=0.2, num_classes=5)
STUDY = dict(epochs=140, batch_size=8, seed=SEED, lr=1e-3, cnn_lr=1e-4, momentum=0.9,
             weight_decay=1e-3, label_smoothing=0.1, plateau_patience=10, plateau_factor=0.1)


# ---------------------------------------------------------------- helpers

def build_model(pretrained=True):
    """HCGN CN-Ti. pretrained=True loads the authors' ImageNet-22k ConvNeXt-T weights."""
    return HCGN_CONVNEXT_TINY(SimpleNamespace(**ARCH, pretrained=pretrained))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def check_finite(tensor, what, context):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{context}: non-finite {what}")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    """Write once: fails if the file already exists."""
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


# ---------------------------------------------------------------- one epoch

def train_one_epoch(model, loader, criterion, optimizer, device, bar=None):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        check_finite(loss, "loss", "training")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
        if bar is not None:
            bar.update(1)
    return loss_sum / total, correct / total


@torch.inference_mode()
def validate(model, loader, device):
    """Shared accuracy, weighted F1 and QWK on the whole validation fold."""
    model.eval()
    truth, preds = [], []
    for x, y in loader:
        logits = model(x.to(device))
        check_finite(logits, "outputs", "validation")
        preds += logits.argmax(1).cpu().tolist()
        truth += y.tolist()
    return score(np.array(truth), np.array(preds))
