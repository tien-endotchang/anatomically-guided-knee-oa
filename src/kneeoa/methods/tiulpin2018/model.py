"""Shared-weight two-patch KL classifier, Tiulpin et al. (2018)."""
import torch
from torch import nn


class KneeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for index, width in enumerate((64, 64, 64, 128, 128, 256)):
            layers.extend((nn.Conv2d(channels, width, 3, stride=2 if index == 0 else 1),
                           nn.BatchNorm2d(width, eps=1e-3), nn.ReLU(inplace=True)))
            if index in (2, 4):
                layers.append(nn.MaxPool2d(2))
            channels = width
        self.branch = nn.Sequential(*layers)
        self.pool = nn.AvgPool2d(10)
        self.dropout = nn.Dropout(.2)
        self.classifier = nn.Linear(512, 5)
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, pair, *, return_maps=False):
        if pair.ndim != 4 or pair.shape[1:] != (2, 128, 128):
            raise ValueError('Expected N x 2 x 128 x 128')
        # Two calls preserve the original per-compartment BN updates.
        maps = tuple(self.branch(patch) for patch in pair.split(1, dim=1))
        features = torch.cat([self.pool(m).flatten(1) for m in maps], dim=1)
        logits = self.classifier(self.dropout(features))
        return (logits, maps) if return_maps else logits
