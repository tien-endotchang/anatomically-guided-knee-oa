#!/usr/bin/env python
"""Input size, parameter count and FLOPs of the DenseNet-DRS baselines.

Builds each network without downloading weights (ImageNet weights do not change
the counts) and runs one 224 x 224 forward pass on CPU. The DRS ensemble is
three DenseNet121 networks, so its parameters and FLOPs are three times one model.

    export PYTHONPATH="$PWD/src"
    python -m kneeoa.methods.densenet_drs.model_stats
    python -m kneeoa.methods.densenet_drs.model_stats --json model_stats.json
"""
import argparse
import json

import torch
from torch.utils.flop_counter import FlopCounterMode

from . import custom_models
from .roi import ROI_SIZE

INPUT = (3, ROI_SIZE, ROI_SIZE)   # grayscale ROI copied to 3 channels, as in dataset.py
BUILDERS = {
    "antonycnn": lambda: custom_models.AntonyCnn(num_classes=5),
    "densenet121": lambda: custom_models.densenet121_model(num_class=5, use_pretrained=False),
}
ENSEMBLE = {"densenet121_drs": ("densenet121", 3)}   # seeds 42, 21, 84


def stats(model):
    model.eval()
    x = torch.zeros(1, *INPUT)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        out = model(x)
    params = sum(p.numel() for p in model.parameters())
    return dict(input=list(INPUT), output=list(out.shape[1:]), params=params,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                size_mb=sum(t.numel() * t.element_size()
                            for t in list(model.parameters()) + list(model.buffers())) / 2**20,
                gflops=counter.get_total_flops() / 1e9)   # per image, 1 multiply-add = 2 FLOPs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--json", help="also write the table to this file")
    args = p.parse_args()

    rows = {name: stats(build()) for name, build in BUILDERS.items()}
    for name, (member, n) in ENSEMBLE.items():
        one = rows[member]
        rows[name] = dict(one, params=one["params"] * n, trainable=one["trainable"] * n,
                          size_mb=one["size_mb"] * n, gflops=one["gflops"] * n)

    print(f"{'model':16} {'input':>13} {'params':>12} {'size MB':>8} {'GFLOPs':>7}")
    for name, r in rows.items():
        shape = "x".join(map(str, r["input"]))
        print(f"{name:16} {shape:>13} {r['params']:>12,} {r['size_mb']:>8.1f} {r['gflops']:>7.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
