"""Tiulpin 2018 QC v2 input preparation and validation-only smoke test."""
import argparse
import json
import os
from pathlib import Path
import platform
import tempfile

import cv2
import h5py
import numpy as np
import PIL
import pydicom

from kneeoa.data.cv_protocol import digest, fold_ids
from kneeoa.data.generate_cv_folds import restore_protocol
from kneeoa.methods.tiulpin2018.preprocessing import ensure_cache, write_json
from kneeoa.methods.tiulpin2018.sources import cohort

root = Path(os.environ['JOB'])
base = Path(os.getenv('OAI_ROOT', Path.home() / 'kneeoa-data/oai'))/'V00'
images = Path(os.getenv('OAI_IMAGES', base))
points = Path(os.getenv('OAI_POINTS', base/'bonefinder_pts'))
most = Path(os.getenv('MOST_ROOT', Path.home() / 'kneeoa-data/most'))


def smoke(path, labels, protocol, info, local):
    import torch
    import sklearn
    from torch.utils.data import DataLoader
    from kneeoa.methods.tiulpin2018.experiment import STUDY
    from kneeoa.methods.tiulpin2018.scheme_c import train_fold, paired_outputs, SEEDS
    from kneeoa.methods.tiulpin2018.dataset import Knees

    device = 'cpu' if local else 'cuda'
    if not local and not torch.cuda.is_available():
        raise RuntimeError('CUDA required. Check allocation and Joint environment. No CPU fallback.')
    workers = 0 if local else int(os.getenv('WORKERS', '2'))
    rows = json.loads((path/'manifest.json').read_text())
    train, val, _ = fold_ids(protocol, 3)
    def select(keys, n):
        if local:
            return [k for k in keys if k in rows]
        selected = []
        for grade in range(5):
            eligible = [k for k in keys if labels[k] == grade and rows[k]['orientation'] == 'standard']
            if len(eligible) < n:
                raise ValueError('Not enough standard knees')
            selected.extend(eligible[:n])
        return selected
    train, val = select(train, 20), select(val, 4)
    config = dict(STUDY, epochs=2, batches=1)
    identity = dict(fold=3, protocol_sha256=digest(protocol),
                    oai_manifest=info['manifest_sha256'], purpose='private-smoke')
    scratch = Path(tempfile.mkdtemp(dir=root, prefix='smoke_'))
    if not local:
        torch.cuda.reset_peak_memory_stats()
    models, stats, hashes = train_fold(scratch/'fold3', path, labels, train, val,
                                      identity, config, workers, device)
    loader = DataLoader(Knees(path, val, labels, stats), batch_size=64, num_workers=workers)
    logits, maps = paired_outputs(models, loader, device)
    if logits.shape != (len(val), 3, 5) or set(maps) != {'single', 'ensemble'}:
        raise ValueError('Invalid validation output')
    for heat in maps.values():
        if heat.shape != (len(val), 2, 10, 10) or not np.isfinite(heat).all() or heat.min() < 0:
            raise ValueError('Invalid Grad-CAM')
    return dict(torch=str(torch.__version__), sklearn=sklearn.__version__, device=device,
                gpu=None if local else torch.cuda.get_device_name(), cuda=torch.version.cuda,
                peak_MiB=None if local else round(torch.cuda.max_memory_allocated()/2**20),
                batch=64, updates_per_seed=2, seeds=list(SEEDS), checkpoints=hashes, workers=workers, train=len(train), val=len(val),
                restored_validation_rows=len(val), test_used=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['preflight', 'oai', 'gpu', 'most', 'local'])
    action = parser.parse_args().action
    if action == 'preflight':
        import torch
        from kneeoa.methods.tiulpin2018 import scheme_c
        for name in ('KNEEOA_OAI_H5', 'KNEEOA_MOST_H5'):
            with h5py.File(os.environ[name], 'r'):
                print(f'{name} opened read-only')
        for dataset, folders in [('oai', (images, points)),
                                 ('most', (most/'preprocess_Knee_Radiographs',
                                           most/'preprocess_Points_Knee_Radiographs'))]:
            if not (root/'inputs'/dataset/'summary.json').is_file():
                for folder in folders:
                    if not folder.is_dir() or not os.access(folder, os.R_OK | os.X_OK):
                        raise FileNotFoundError(f'Cannot access {folder}')
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA device. Check allocation and CUDA_VISIBLE_DEVICES.')
        torch.ones(1, device='cuda').sum().item()
        print(f'CUDA: {torch.cuda.get_device_name()}, seeds: {scheme_c.SEEDS}')
        return
    if action == 'gpu':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Check allocation and PY. No CPU fallback.')
    local = action == 'local'
    dataset = 'most' if action == 'most' else 'oai'
    root.mkdir(parents=True, exist_ok=True)
    if local and 'OAI_IMAGES' not in os.environ:
        raise ValueError('Set OAI_IMAGES to the local sample folder')
    protocol = restore_protocol(Path(os.environ['KNEEOA_OAI_H5']))
    h5 = Path(os.environ['KNEEOA_MOST_H5'])
    labels, records = cohort(dataset, h5)
    if not local:
        expected = (8944, 4504) if dataset == 'oai' else (5376, 2731)
        if (len(labels), len({k[:-2] for k in labels})) != expected:
            raise ValueError('Unexpected cohort size')
    path = root/'inputs'/('sample' if local else dataset)
    img, pts = images, points
    if dataset == 'most':
        img, pts = most/'preprocess_Knee_Radiographs', most/'preprocess_Points_Knee_Radiographs'
    training_started = (root/'runs'/'scheme_c').exists()
    info = ensure_cache(path, dataset, img, pts, labels, records, sample=local,
                        allow_build=local or (action != 'gpu' and not training_started))
    report = dict(stage=action, source=os.environ['KNEEOA_REVISION'], cache=info, python=platform.python_version(),
                  cv2=cv2.__version__, numpy=np.__version__, h5py=h5py.__version__,
                  pillow=PIL.__version__, pydicom=pydicom.__version__, protocol=digest(protocol))
    if not local and (info['knees'], info['subjects']) != expected:
        raise ValueError('Unexpected verified cache size')
    if action in ('gpu', 'local'):
        report['smoke'] = smoke(path, labels, protocol, info, local)
    output = root/f'{action}_summary.json'
    tmp = Path(tempfile.mkdtemp(dir=root))/'summary.json'
    write_json(tmp, report)
    tmp.replace(output)
    tmp.parent.rmdir()
    print(json.dumps(report, indent=2))
    print('Return this aggregate only:', output)


if __name__ == '__main__':
    main()
