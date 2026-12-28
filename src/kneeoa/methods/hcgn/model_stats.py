#!/usr/bin/env python
"""Input size, parameter count and FLOPs of the HCGN baseline (CN-Ti 384).

Builds the network without downloading weights (they do not change the counts)
and runs one 384 x 384 forward pass on CPU. FlopCounterMode counts the
convolutions and matrix products; the GAT message passing adds little.

    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.hcgn.model_stats
"""
import torch
from torch.utils.flop_counter import FlopCounterMode

from .roi import ROI_SIZE
from .train import build_model

INPUT = (3, ROI_SIZE, ROI_SIZE)   # grayscale ROI copied to 3 channels, as in dataset.py


def main():
    model = build_model(pretrained=False).eval()
    x = torch.zeros(1, *INPUT)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        out = model(x)
    params = sum(p.numel() for p in model.parameters())
    backbone = sum(p.numel() for p in model.backbone.parameters())
    print(f"input {'x'.join(map(str, INPUT))}, output {tuple(out.shape[1:])}")
    print(f"params {params:,} (ConvNeXt-T backbone {backbone:,}, GAT/FT/head {params - backbone:,})")
    print(f"GFLOPs per image {counter.get_total_flops() / 1e9:.2f}")   # 1 multiply-add = 2 FLOPs


if __name__ == "__main__":
    main()
