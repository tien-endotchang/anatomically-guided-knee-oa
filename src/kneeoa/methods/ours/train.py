"""CE/argmax training path from Joint-KneeOA-Grading/train.py."""
import h5py
import numpy as np
import torch
from tqdm.auto import tqdm

from .model import HEADS
from .myutils import compute_class_weights


def targets_for(kl, aux, missing):
    targets = {'kl': kl}
    if aux is not None:
        if missing != 'mask':
            raise ValueError('Missing OARSI grades must be masked')
        if aux.shape != (len(kl), 1, 6):
            raise ValueError('Expected six OAI features per knee')
        if not (((aux == -999) | ((aux >= 0) & (aux <= 3) & (aux == aux.round()))).all()):
            raise ValueError('Invalid OARSI grade')
        for i, name in enumerate(list(HEADS)[1:]):
            targets[name] = aux[:, 0, i].long()
    return targets


def training_weights(config, train_pids):
    with h5py.File(config.H5_FILE, 'r') as hf:
        kl = torch.tensor([int(hf[k]['kl_grade'][0]) for k in train_pids])
        aux = None
        if config.task == 'kl_oarsi':
            aux = torch.tensor(np.stack([hf[k]['aux_feature'][:] for k in train_pids]))
    weights = {}
    for name, grades in targets_for(kl, aux, config.missing).items():
        counts = np.bincount(grades[grades != -999].numpy(), minlength=HEADS[name])
        if not counts.sum():
            raise ValueError(f'No training labels for {name}')
        weights[name] = compute_class_weights(counts, config.DEVICE)
    return weights


def run_epoch(loader, model, criterion, optimizer, device, is_training, config, desc=""):
    model.train(is_training)
    legacy_loss, weighted_loss, num_processed_samples = 0.0, 0.0, 0
    head_sums = {name: 0.0 for name in config.OARSI_TASKS}
    head_counts = dict.fromkeys(head_sums, 0)
    all_preds = {task: [] for task in config.OARSI_TASKS}
    all_labels = {task: [] for task in config.OARSI_TASKS}
    progress_bar = tqdm(loader, desc=desc, leave=False)
    for list_of_patch_bags, labels_batch, group_name, list_of_features in progress_bar:
        moved_bags = [bag.to(device, non_blocking=True) for bag in list_of_patch_bags]
        targets = targets_for(labels_batch, list_of_features, config.missing)
        targets = {k: v.to(device) for k, v in targets.items()}
        if is_training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(is_training):
            outputs, _, _, _ = model(moved_bags)
            if config.task == 'kl':
                loss = criterion(outputs, targets['kl'])
                loss_dict = {'kl': loss.item()}
                outputs = {'kl': outputs}
            else:
                loss, loss_dict = criterion(outputs, targets)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if is_training:
                loss.backward()
                optimizer.step()

        # Both epoch monitors use the original batch-size weighting.
        legacy_loss += sum(loss_dict.values()) * labels_batch.size(0)
        weighted_loss += loss.item() * labels_batch.size(0)
        # Average the batch CE of each head over batches with valid labels.
        for name, value in loss_dict.items():
            head_sums[name] += value * labels_batch.size(0)
            head_counts[name] += labels_batch.size(0)
        num_processed_samples += labels_batch.size(0)
        for task, out in outputs.items():
            valid = targets[task] != -999
            all_preds[task].extend(out.detach().argmax(1)[valid].cpu().tolist())
            all_labels[task].extend(targets[task][valid].cpu().tolist())
        progress_bar.set_postfix(loss=loss.item())
    if not num_processed_samples or num_processed_samples != len(loader.dataset):
        raise ValueError('Incomplete epoch')
    if any(not labels for labels in all_labels.values()):
        raise ValueError('A head has no valid labels')
    losses = dict(legacy=legacy_loss / num_processed_samples,
                  weighted=weighted_loss / num_processed_samples,
                  heads={h: head_sums[h] / head_counts[h] for h in head_sums})
    return losses, all_labels, all_preds, num_processed_samples
