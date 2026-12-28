"""Ablation of the OARSI loss weight for the joint KL + OARSI model.

Each weight trains five folds with the final model's (P0) settings, so only the
weight changes. The table reports validation scores. The test set is never used.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import config as paths
from .model import BN_MOMENTUM, HEADS
from .train_k_fold import main as train_five_folds

METRICS = {'KL Acc': 'acc', 'KL F1': 'f1', 'KL Kappa': 'kappa'}


def train(weight, directory, args):
    train_five_folds(SimpleNamespace(
        task='kl_oarsi', oarsi_weight=weight, H5_FILE=args.h5, CHECKPOINT_DIR=str(directory),
        smoke_dir=args.smoke_dir, missing='mask', SEED=42, DEFAULT_MAX_PIXEL_VALUE=65535.,
        OARSI_TASKS=HEADS, LEARNING_RATE=1e-4, WEIGHT_DECAY=1e-4, BATCH_SIZE=16,
        NUM_EPOCHS=args.epochs, DEVICE=args.device, bn_momentum=BN_MOMENTUM,
        scheduler_loss='legacy', inference_bn='per_knee'), skip_complete=True)


def validation_row(weight, directory):
    """Mean and SD over the five folds, at each fold's selected checkpoint."""
    folds = [json.loads((directory / f'best_model_avg_kappa_fold{i}.pth.json').read_text())
             for i in range(1, 6)]
    row = {'OARSI loss weight': weight}
    for name, key in METRICS.items():
        values = [fold['validation_metrics']['kl'][key] for fold in folds]
        row[name] = f'{np.mean(values):.4f}'
        row[name + ' SD'] = f'{np.std(values):.4f}'
    return row


def write_table(out):
    """Include every finished weight, also those from earlier or parallel runs."""
    finished = {float(p.parent.name.removeprefix('weight_')): p.parent
                for p in out.glob('weight_*/completed.json')}
    rows = [validation_row(w, finished[w]) for w in sorted(finished, reverse=True)]
    with (out / 'validation_table.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('\nValidation, mean of five folds')
    for row in rows:
        print(' | '.join(f'{k}: {v}' for k, v in row.items()))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=float, nargs='+', default=[1.0, 0.5, 0.2])
    parser.add_argument('--h5', default=str(paths.DEFAULT_H5_FILE))
    parser.add_argument('--out', type=Path, default=paths.OURS.parent / 'ours_loss_weight')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke-dir', help='Only for the isolated 14-patient test')
    args = parser.parse_args()
    for weight in args.weights:
        directory = args.out / f'weight_{weight}'
        print(f'\n=== OARSI loss weight {weight} ===')
        train(weight, directory, args)
        write_table(args.out)


if __name__ == '__main__':
    cli()
