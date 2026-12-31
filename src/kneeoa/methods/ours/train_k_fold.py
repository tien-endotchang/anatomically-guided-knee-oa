"""Train Ours on the fixed OAI folds. Adapted from Joint-KneeOA-Grading."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from kneeoa.data.cv_protocol import digest, fold_ids
from .dataset import KneeMILDataset, check_h5, mil_collate_fn
from .losses import CrossEntropy_MultiTask
from .model import BN_MOMENTUM, HEADS, build_model, checkpoint_selection, set_eval_bn, validation_qwk
from .myutils import calculate_mean_std, compute_metrics, create_transforms
from .train import run_epoch, training_weights


def selection_score(task, metrics, selection):
    primary = validation_qwk(task, metrics)
    if selection == checkpoint_selection(task):
        return primary
    if task == 'kl_oarsi' and selection in ('kl', 'balanced'):
        kl = metrics['kl']['kappa']
        if selection == 'kl':
            return kl
        return .5 * (kl + np.mean([metrics[h]['kappa'] for h in HEADS if h != 'kl']))
    raise ValueError('Unknown checkpoint objective')


def save_best_model(model, task, metrics, best, directory, fold, epoch, protocol_sha256,
                    *, objective=None, eval_bn=None):
    selection = objective or checkpoint_selection(task)
    score = selection_score(task, metrics, selection)
    if not np.isfinite(score) or score <= best:
        return best
    path = directory / f'best_model_{selection}_kappa_fold{fold+1}.pth'
    torch.save(model.state_dict(), path)
    metadata = dict(fold=fold, epoch=epoch, selection_metric='kappa', selection=selection,
                    validation_qwk=score, validation_metrics=metrics, protocol_sha256=protocol_sha256)
    if eval_bn is not None:
        metadata['eval_bn'] = eval_bn
    Path(str(path) + '.json').write_text(json.dumps(metadata, default=float, allow_nan=False))
    print(f'Saved {path.name}, epoch {epoch}, validation QWK {score:.5f}')
    return score


# A tiny validation group can have undefined QWK. Never select that epoch.
def for_log(metrics):
    return {name: {k: float(v) if np.isfinite(v) else None for k, v in values.items()}
            for name, values in metrics.items()}


def git_commit():
    root = Path(__file__).resolve().parents[4]
    if (root / '.git').exists():
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    return None


def result_hashes(directory, selection):
    # Only digest the known training artifacts. A partial run has no completion file.
    names = ['config.json', 'cv_folds.json']
    cfg = json.loads((directory/'config.json').read_text())
    selections = cfg.get('checkpoints', [selection])
    for i in range(1, 6):
        names.extend([f'history_fold{i}.jsonl', f'training_complete_fold{i}.json',
                      f'mean_std_train_patches_fold{i}.npy', f'class_weights_fold{i}.json'])
        for objective in selections:
            checkpoint = f'best_model_{objective}_kappa_fold{i}.pth'
            names.extend([checkpoint, checkpoint + '.json'])
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}


def main(config, *, skip_complete=False):
    config.selection = checkpoint_selection(config.task)
    protocol = check_h5(config.H5_FILE, config.task, smoke_dir=config.smoke_dir)
    directory = Path(config.CHECKPOINT_DIR)
    config.git_commit = git_commit()
    config.h5_mtime_ns = Path(config.H5_FILE).stat().st_mtime_ns
    config.protocol_sha256 = digest(protocol)
    if skip_complete and hasattr(config, 'oarsi_weight'):
        from .loss_resume import train_weight
        return train_weight(config, protocol, directory)
    if skip_complete and complete_run(config, directory):
        return
    initialize(config, protocol, directory)
    seed_run(config)
    for fold in range(protocol['n_folds']):
        fit_fold(config, protocol, directory, fold)
    finish_run(config, directory)


def complete_run(config, directory):
    complete = directory / 'completed.json'
    if directory.exists():
        if (complete.is_file() and json.loads((directory / 'config.json').read_text()) == vars(config)
                and json.loads(complete.read_text()) == result_hashes(directory, config.selection)):
            print(f'Skipping verified complete run: {directory}')
            return True
        raise FileExistsError(f'Incomplete or different run: {directory}. Move it aside before retrying.')
    return False


def initialize(config, protocol, directory):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.json').write_text(json.dumps(vars(config), indent=2))
    (directory / 'cv_folds.json').write_text(json.dumps(protocol))


def finish_run(config, directory):
    complete = directory / 'completed.json'
    complete.write_text(json.dumps(result_hashes(directory, config.selection), indent=2))


def seed_run(config):
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed(config.SEED)


def fit_fold(config, protocol, directory, fold):
    # Only the loss-weight ablation sets these two. The defaults keep the usual training.
    oarsi_weight = getattr(config, 'oarsi_weight', 0.5)
    eval_bn = getattr(config, 'inference_bn', None)
    train_pids, val_pids, _ = fold_ids(protocol, fold + 1)
    print(f"Fold {fold+1} — train: {len(train_pids)}, val: {len(val_pids)}")

    # Compute or load mean/std: normalizing input data before feeding it into the model.
    fold_normalization_path = directory / f'mean_std_train_patches_fold{fold+1}.npy'
    mean, std = calculate_mean_std(config.H5_FILE, train_pids, fold_normalization_path, config.DEFAULT_MAX_PIXEL_VALUE)
    print(f"Mean: {mean}, Std: {std}")
    train_transform, val_transform = create_transforms(mean, std)
    train_ds = KneeMILDataset(config.H5_FILE, train_pids, config.task, train_transform)
    val_ds = KneeMILDataset(config.H5_FILE, val_pids, config.task, val_transform)
    weights = training_weights(config, train_pids)
    train_loader = DataLoader(train_ds, config.BATCH_SIZE, shuffle=True, collate_fn=mil_collate_fn)
    val_loader = DataLoader(val_ds, config.BATCH_SIZE, shuffle=False, collate_fn=mil_collate_fn)
    model = build_model(config.task).to(config.DEVICE)
    if eval_bn:
        set_eval_bn(model, eval_bn)
    criterion = (torch.nn.CrossEntropyLoss(weight=weights['kl']) if config.task == 'kl'
                 else CrossEntropy_MultiTask(weights, oarsi_weight))
    applied = weights if config.task == 'kl' else criterion.class_weights
    (directory / f'class_weights_fold{fold+1}.json').write_text(
        json.dumps({h: w.tolist() for h, w in applied.items()}, indent=2, allow_nan=False))
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

    # ----------------- Training Loop ----------------- #
    best = -np.inf
    for epoch in range(config.NUM_EPOCHS):
        epoch_num = epoch + 1

        lr = optimizer.param_groups[0]['lr']
        # Train
        train_losses, train_labels, train_preds, _ = run_epoch(
            train_loader, model, criterion, optimizer, config.DEVICE,
            is_training=True, config=config,
            desc=f"Epoch {epoch_num}/{config.NUM_EPOCHS} [Train]"
        )
        train_metrics = compute_metrics(train_labels, train_preds)
        # Validate
        val_losses, val_labels, val_preds, _ = run_epoch(
            val_loader, model, criterion, None, config.DEVICE,
            is_training=False, config=config,
            desc=f"Epoch {epoch_num}/{config.NUM_EPOCHS} [Val]"
        )
        scheduler_value = val_losses[config.scheduler_loss]
        scheduler.step(scheduler_value)

        val_metrics = compute_metrics(val_labels, val_preds)
        kl0 = np.asarray(val_labels['kl']) == 0
        recall0 = float(np.mean(np.asarray(val_preds['kl'])[kl0] == 0)) if kl0.any() else None
        print(epoch_num, lr, scheduler_value, train_metrics, val_metrics)
        with (directory / f'history_fold{fold+1}.jsonl').open('a') as log:
            log.write(json.dumps(dict(epoch=epoch_num, train=for_log(train_metrics), val=for_log(val_metrics),
                                      lr=lr, next_lr=optimizer.param_groups[0]['lr'],
                                      scheduler_value=scheduler_value,
                                      val_kl0_n=int(kl0.sum()), val_kl0_recall=recall0,
                                      train_loss=train_losses['legacy'], val_loss=val_losses['legacy'],
                                      train_weighted_loss=train_losses['weighted'],
                                      val_weighted_loss=val_losses['weighted'],
                                      train_head_losses=train_losses['heads'],
                                      val_head_losses=val_losses['heads']), allow_nan=False) + '\n')
        best = save_best_model(model, config.task, val_metrics, best, directory, fold,
                               epoch_num, digest(protocol), eval_bn=eval_bn)

    if not np.isfinite(best):
        raise ValueError('No finite validation QWK for this fold')
    with (directory / f'training_complete_fold{fold+1}.json').open('w') as handle:
        json.dump(dict(fold=fold, epochs=config.NUM_EPOCHS, protocol_sha256=digest(protocol),
                       **({'eval_bn': eval_bn} if eval_bn else {})), handle)
    print("Training finished.")


def cli():
    from . import config as paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['kl', 'kl_oarsi'], required=True)
    parser.add_argument('--smoke-dir', help='Only for the isolated 14-patient test')
    parser.add_argument('--h5')
    parser.add_argument('--out', '--checkpoint_dir')
    parser.add_argument('--epochs', '--num_epochs', type=int, default=200)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-complete', action='store_true', help='Skip a verified matching five-fold run')
    args = parser.parse_args()
    if args.smoke_dir and not (args.h5 and args.out):
        parser.error("Smoke tests require isolated --h5 and --out paths")
    args.h5 = args.h5 or str(paths.DEFAULT_H5_FILE)
    args.out = args.out or str(paths.CHECKPOINTS[args.task])
    if args.epochs < 1:
        parser.error('Use positive epochs.')
    args.missing = 'mask' if args.task == 'kl_oarsi' else None
    main(SimpleNamespace(task=args.task, smoke_dir=args.smoke_dir, missing=args.missing, H5_FILE=args.h5,
                         CHECKPOINT_DIR=args.out, SEED=42, DEFAULT_MAX_PIXEL_VALUE=65535.,
                         OARSI_TASKS=HEADS if args.task == 'kl_oarsi' else {'kl': 5},
                         LEARNING_RATE=1e-4, WEIGHT_DECAY=1e-4, BATCH_SIZE=16,
                         NUM_EPOCHS=args.epochs, DEVICE=args.device,
                         bn_momentum=BN_MOMENTUM, scheduler_loss='legacy'),
         skip_complete=args.skip_complete)


if __name__ == '__main__':
    cli()
