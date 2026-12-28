"""OAI and MOST evaluation using the original per-fold checkpoint format."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from kneeoa.data.cv_protocol import digest, load_protocol
from .dataset import PATCH_SHAPE, KneeMILDataset, check_h5, mil_collate_fn
from .model import HEADS, build_model, checkpoint_selection, validation_qwk
from .myutils import create_transforms, compute_metrics
from .train import targets_for


def most_ids(path, *, check_patches=False):
    # test_MOST_KL.py + dataset.py: metadata keys and invalid KL are excluded.
    with h5py.File(path) as hf:
        if not {'subject_ids', 'image_ids', 'patch_point_indices'} <= set(hf):
            raise ValueError('Expected a MOST HDF5')
        keys = [k for k in hf if k.endswith(('_L', '_R'))]
        ids = []
        for key in keys:
            knee = hf[key]
            grade = knee['kl_grade'][0]
            if grade in (-999, 8, 9):
                continue
            if grade not in range(5) or (check_patches and knee['patches'].shape != PATCH_SHAPE):
                raise ValueError(f'Invalid MOST input for {key}')
            ids.append(key)
    if not ids:
        raise ValueError('Empty MOST test set')
    print(f'MOST: {len(ids)} of {len(keys)} knees have valid KL')
    return ids


def load_fold(model_directory, protocol, fold, task, selection, device, *, allow_alternative=False):
    from .model import set_eval_bn
    from .train_k_fold import selection_score
    if selection != checkpoint_selection(task) and not (
            allow_alternative and task=='kl_oarsi' and selection in ('kl','balanced')):
        raise ValueError('Incorrect checkpoint selection for task')
    metrics = 'kappa'
    model = build_model(task)
    ckpt_name = f"best_model_{selection}_{metrics}_fold{fold+1}.pth"
    ckpt_path = str(model_directory / ckpt_name)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Missing validation-best checkpoint: {ckpt_path}')
    metadata = json.loads(Path(ckpt_path + '.json').read_text())
    completed = json.loads((model_directory / f'training_complete_fold{fold+1}.json').read_text())
    for info in (metadata, completed):
        if info['fold'] != fold or info['protocol_sha256'] != digest(protocol):
            raise ValueError('Fold checkpoint provenance mismatch')
    if metadata.get('eval_bn', 'running') != completed.get('eval_bn', 'running'):
        raise ValueError('Inconsistent checkpoint normalization mode')
    if metadata['selection_metric'] != metrics:
        raise ValueError('Validation checkpoint selection metric mismatch')
    score = selection_score(task, metadata['validation_metrics'], selection)
    if not np.isfinite(score) or metadata.get('selection', selection) != selection:
        raise ValueError('Invalid checkpoint score or selection')
    if not np.isclose(score, metadata.get('validation_qwk', score)):
        raise ValueError('Checkpoint QWK differs from validation metrics')
    config_path = model_directory / 'config.json'
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        mode = cfg.get('inference_bn', 'running')
        if cfg.get('task', task) != task or mode != metadata.get('eval_bn', 'running'):
            raise ValueError('Checkpoint disagrees with training task or inference BN')
        if mode == 'per_knee' and selection == checkpoint_selection(task):
            from .p0 import inventory, verify_files
            hashes = inventory(model_directory, task)
            names = ['config.json', ckpt_name, ckpt_name + '.json',
                     f'training_complete_fold{fold+1}.json', f'mean_std_train_patches_fold{fold+1}.npy']
            verify_files(model_directory, {name: hashes[name] for name in names})
    mean, std = np.load(model_directory / f'mean_std_train_patches_fold{fold+1}.npy')
    _, val_transform = create_transforms(mean, std)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
    set_eval_bn(model, metadata.get('eval_bn', 'running'))
    return model.to(device).eval(), val_transform


@torch.no_grad()
def predict(model, loader, device, missing):
    ids, labels, probs = [], {}, {}
    for bags, kl, names, aux in tqdm(loader, desc='Test', leave=False):
        outputs, _, _, _ = model([bag.to(device) for bag in bags])
        if torch.is_tensor(outputs):
            outputs = {'kl': outputs}
        ids.extend(names)
        for name, target in targets_for(kl, aux, missing).items():
            labels.setdefault(name, []).extend(target.tolist())
            probs.setdefault(name, []).append(outputs[name].softmax(1).cpu().numpy())
    if ids != list(loader.dataset.sample_group_names):
        raise ValueError('Prediction IDs differ from expected test order')
    rows = {'ids': np.asarray(ids)}
    valid_labels, valid_preds = {}, {}
    for name in labels:
        y = np.asarray(labels[name])
        p = np.concatenate(probs[name])
        if not np.isfinite(p).all():
            raise ValueError('Non-finite predictions')
        valid = y != -999
        if not valid.any():
            raise ValueError(f'No labels for {name}')
        rows['true_' + name] = y
        rows['prob_' + name] = p
        rows['pred_' + name] = p.argmax(1)
        valid_labels[name], valid_preds[name] = y[valid], p.argmax(1)[valid]
    metrics = compute_metrics(valid_labels, valid_preds)
    for name in metrics:
        metrics[name]['n'] = len(valid_labels[name])
    return rows, metrics


def result_hashes(out):
    files = ['metrics.json', *(f'test_pred_fold{i}.npz' for i in range(1, 6))]
    return {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files}


def main(args):
    directory = args.models
    protocol = load_protocol(directory / 'cv_folds.json', smoke_dir=args.smoke_dir)
    legacy = directory / 'patch_experiment.json'
    if legacy.exists() and json.loads(legacy.read_text()).get('kind') != 'landmark':
        raise ValueError('Expected landmark-trained weights')
    config = json.loads((directory / 'config.json').read_text())
    if list(config['OARSI_TASKS']) != (list(HEADS) if args.task == 'kl_oarsi' else ['kl']):
        raise ValueError('Model heads differ from the checkpoint configuration')
    if args.dataset == 'oai':
        ids = check_h5(args.h5, args.labels, smoke_dir=args.smoke_dir)['test_ids']
    else:
        ids = most_ids(args.h5)
    if args.skip_complete:
        from .train_k_fold import result_hashes as training_hashes
        if json.loads((directory / 'completed.json').read_text()) != training_hashes(directory, args.selection):
            raise ValueError(f'Training artifacts changed: {directory}')
        inputs = dict(dataset=args.dataset, task=args.task, labels=args.labels,
                      models=str(directory.resolve()), protocol=digest(protocol),
                      train_sha256=hashlib.sha256((directory / 'completed.json').read_bytes()).hexdigest(),
                      h5=str(Path(args.h5).resolve()), h5_mtime_ns=Path(args.h5).stat().st_mtime_ns)
        marker = args.out / 'completed.json'
        if args.out.exists():
            if marker.is_file() and json.loads(marker.read_text()) == dict(inputs=inputs, files=result_hashes(args.out)):
                print(f'Skipping verified complete inference: {args.out}')
                return
            raise FileExistsError(f'Incomplete or different inference: {args.out}. Move it aside before retrying.')
    args.out.mkdir(parents=True, exist_ok=False)
    info = dict(vars(args), protocol_sha256=digest(protocol), folds=[], checkpoints=[],
                training_missing=config.get('missing', 'unspecified in original config'))
    info['training_config'] = {k: config.get(k) for k in ('git_commit', 'bn_momentum', 'scheduler_loss', 'inference_bn')}
    if args.task == 'kl_oarsi' and config.get('missing') != 'mask':
        print('Warning: historical model. Masked training and validation are not confirmed.')
    for fold in range(protocol['n_folds']):
        model, transform = load_fold(directory, protocol, fold, args.task, args.selection, args.device)
        name = f'best_model_{args.selection}_kappa_fold{fold+1}.pth'
        meta = json.loads((directory / (name + '.json')).read_text())
        info['checkpoints'].append(dict(file=name, epoch=meta['epoch'],
            validation_qwk=validation_qwk(args.task, meta['validation_metrics'])))
        ds = KneeMILDataset(args.h5, ids, args.labels, transform)
        loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=mil_collate_fn)
        rows, metrics = predict(model, loader, args.device, args.missing)
        np.savez_compressed(args.out / f'test_pred_fold{fold+1}.npz', **rows)
        print(f'Fold {fold+1}', metrics)
        info['folds'].append(metrics)
    info['summary'] = {}
    for task in metrics:
        info['summary'][task] = {}
        for key in ('acc', 'f1', 'kappa'):
            values = [m[task][key] for m in info['folds']]
            info['summary'][task][key] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
    (args.out / 'metrics.json').write_text(json.dumps(info, indent=2, default=str, allow_nan=False))
    if args.skip_complete:
        marker.write_text(json.dumps(dict(inputs=inputs, files=result_hashes(args.out)), indent=2))


def cli():
    from . import config as paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', '--model_dir', '--cv_model_dir', type=Path)
    parser.add_argument('--h5')
    parser.add_argument('--out', '--checkpoint_dir', type=Path)
    parser.add_argument('--dataset', choices=['oai', 'most'], required=True)
    parser.add_argument('--task', choices=['kl', 'kl_oarsi'], required=True)
    parser.add_argument('--kl-only-eval', action='store_true', help='Evaluate KL alone on OAI with a joint model')
    parser.add_argument('--smoke-dir', help='Only for the isolated 14-patient test')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-complete', action='store_true', help='Reuse verified inference results')
    args = parser.parse_args()
    if args.smoke_dir and not (args.h5 and args.out and args.models):
        parser.error("Smoke tests require isolated --h5, --models and --out paths")
    args.h5 = args.h5 or str(paths.DEFAULT_H5_FILE if args.dataset == 'oai' else paths.MOST_H5_FILE)
    args.models = args.models or paths.CHECKPOINTS[args.task]
    args.out = args.out or paths.RESULTS[args.dataset][args.task]
    args.labels = 'kl' if args.dataset == 'most' or args.kl_only_eval else args.task
    if args.smoke_dir and args.dataset == 'most':
        if Path(args.h5).resolve() != (Path(args.smoke_dir) / 'most_fixture.h5').resolve():
            parser.error('MOST smoke inference requires the isolated test fixture')
    args.selection = checkpoint_selection(args.task)
    args.missing = 'mask' if args.labels == 'kl_oarsi' else None
    main(args)


if __name__ == '__main__':
    cli()
