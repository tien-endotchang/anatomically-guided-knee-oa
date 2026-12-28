"""ImageNet SE encoders with independent grading heads."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from kneeoa.evaluation.cohorts import HEADS

A = "se_resnet50"
B = "se_resnext50_32x4d"
WEIGHTS = {
    A: "dba814226260c5ab279ffab5f09581f1422c29cc8566b979959e3389ae94f7f4",
    B: "a885f0e582680aedaad378471620e0143401e1eee7fd3a240dc3749838d129fa",
}
ORDER = ("kl", "ostl", "osfl", "jsnl", "ostm", "osfm", "jsnm")
CONFIGS = {"kl": A, "joint_a": A, "joint_b": B}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Grader(nn.Module):
    def __init__(self, config, weights=None):
        super().__init__()
        import pretrainedmodels
        from safetensors.torch import load_file

        name = CONFIGS[config]
        backbone = getattr(pretrainedmodels, name)(pretrained=None)
        if weights is not None:
            path = weights / f"{name}.safetensors"
            if sha(path) != WEIGHTS[name]:
                raise ValueError("Unexpected ImageNet weights")
            backbone.load_state_dict(load_file(str(path)), strict=True)
        self.encoder = nn.Sequential(
            *(getattr(backbone, f"layer{i}") for i in range(5))
        )
        # The original ResNet wrapper initializes an unused one-output FC.
        # Consume the same RNG draws before creating the actual grading heads.
        nn.Linear(2048, 1)
        heads = ORDER[:1] if config == "kl" else ORDER
        self.heads = nn.ModuleDict(
            {
                h: nn.Sequential(
                    nn.Dropout(0.5), nn.Linear(2048, 5 if h == "kl" else 4)
                )
                for h in heads
            }
        )

    def forward(self, x):
        features = F.adaptive_avg_pool2d(self.encoder(x), 1).flatten(1)
        return {h: head(features) for h, head in self.heads.items()}


def loss(outputs, targets):
    # Targets always follow the shared HDF5 order. Skip missing rows per task.
    terms = []
    for h, z in outputs.items():
        y = targets[:, HEADS.index(h)]
        valid = y != -999
        terms.append(
            F.cross_entropy(z, y, ignore_index=-999, reduction="sum")
            / valid.sum().clamp_min(1)
        )
    return sum(terms) / len(terms)


def start_epoch(model, epoch, optimizer=None):
    """One-based schedule. Preserve Adam moments when adding encoder parameters."""
    model.train()
    model.encoder.requires_grad_(epoch > 1)
    if epoch == 1:
        return torch.optim.Adam(model.heads.parameters(), lr=0.01, weight_decay=0.0001)
    if epoch == 2:
        optimizer.add_param_group({"params": model.encoder.parameters()})
    for group in optimizer.param_groups:
        group["lr"] = 0.001 if epoch == 2 else 0.0001
    return optimizer


def predictions(logits, other=None):
    if other is not None:
        if logits.keys() != other.keys() or any(
            logits[h].shape != other[h].shape for h in logits
        ):
            raise ValueError("Inconsistent ensemble heads")
        logits = {h: (z + other[h]) / 2 for h, z in logits.items()}
    return {h: z.softmax(1) for h, z in logits.items()}
