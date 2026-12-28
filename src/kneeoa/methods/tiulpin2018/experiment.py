"""Run Tiulpin 2018 on the frozen study cohorts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import torch
import numpy as np
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.environment import record as record_environment
from kneeoa.data.cv_protocol import digest, fold_ids, load_protocol
from kneeoa.evaluation.classification import score, summarize
from kneeoa.evaluation.predictions import read_fold
from .dataset import Knees, LimitedSampler, bootstrap, statistics
from .model import KneeNet
from .preprocessing import validate, write_json
from .sources import cohort

SEED = 42
STUDY = dict(epochs=100, batches=500, batch_size=64, seed=SEED, bootstrap=15,
             lr=.01, weight_decay=.0001, width=64, dropout=.2)
SMOKE = dict(STUDY, epochs=2, batches=1, batch_size=4)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        probs.append(model(x.to(device)).softmax(1).cpu())
        targets.append(y)
    p = torch.cat(probs).numpy()
    if not np.isfinite(p).all():
        raise ValueError('Non-finite predictions')
    return dict(ids=np.asarray(loader.dataset.ids), true_kl=torch.cat(targets).numpy(),
                prob_kl=p, pred_kl=p.argmax(1))


def fit(directory, labels, train, val, path, identity, workers, device):
    cfg = identity['config']
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    kwargs = dict(batch_size=cfg['batch_size'], num_workers=workers)
    sample = bootstrap(train, labels, 1, cfg.get('stats_seed', cfg['seed']), shuffle=True)
    stats = statistics(DataLoader(Knees(directory, sample, labels), **kwargs))
    # Upstream re-seeds NumPy each epoch. Reuse that fixed bootstrap and
    # draw a fresh random permutation of its indices on each iteration.
    pool = bootstrap(train, labels, cfg['bootstrap'], cfg['seed'])
    sampler = LimitedSampler(len(pool), cfg['batches'] * cfg['batch_size'])
    training = DataLoader(Knees(directory, pool, labels, stats, augment=True),
                          sampler=sampler, persistent_workers=workers > 0, **kwargs)
    validation = DataLoader(Knees(directory, val, labels, stats),
                            persistent_workers=workers > 0, **kwargs)
    model = KneeNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    best = -float('inf')
    path.mkdir(parents=True, exist_ok=False)
    write_json(path/'settings.json', dict(**identity, stats=stats, workers=workers,
                                         torch=str(torch.__version__), device=str(device)))
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total = torch.zeros((), device=device)
        for x, y in training:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.detach()
        prediction = predict(model, validation, device)
        metrics = score(prediction['true_kl'], prediction['pred_kl'])
        record = dict(epoch=epoch, updates=epoch * len(training),
                      train_loss=float(total) / len(training), validation=metrics)
        line = json.dumps(record, allow_nan=False)
        print('Fold', identity['fold'], 'seed', cfg['seed'], line, flush=True)
        with (path/'history.jsonl').open('a') as log:
            print(line, file=log)
        if metrics['kappa'] > best:
            best = metrics['kappa']
            torch.save(dict(**identity, stats=stats, selection=record, model=model.state_dict()),
                       path/'best.tmp')
            (path/'best.tmp').replace(path/'best.pt')
    # Only completed runs are eligible for inference.
    write_json(path/'complete.json', dict(updates=record['updates'], sha256=file_hash(path/'best.pt')))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path, identity, device):
    done = json.loads((path/'complete.json').read_text())
    checkpoint = path/'best.pt'
    cfg = identity['config']
    if (done['updates'] != cfg['epochs'] * cfg['batches']
            or file_hash(checkpoint) != done['sha256']):
        raise ValueError('Incomplete run or changed weights')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if any(state[k] != v for k, v in identity.items()):
        raise ValueError('Unexpected configuration, fold, split or training cache')
    model = KneeNet()
    model.load_state_dict(state['model'])
    return model.to(device), state['stats'], done['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'test-oai', 'test-most', 'all', 'smoke'])
    parser.add_argument('--inputs', type=Path, default=RUNS/'tiulpin2018/inputs_v1')
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--h5', type=Path, default=os.environ.get('KNEEOA_MOST_H5'))
    parser.add_argument('--fold', type=int, choices=range(1, 6))
    parser.add_argument('--workers', type=int, default=0 if sys.platform == 'darwin' else 4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.fold and args.action != 'train':
        parser.error('--fold is only for train')
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    record_environment(args.device, sys.argv[1:])
    smoke = args.action == 'smoke'
    cfg = SMOKE if smoke else STUDY
    root = args.runs/'tiulpin2018'/('smoke' if smoke else 'kl')
    protocol = load_protocol()
    oai = args.inputs if smoke else args.inputs/'oai'
    labels, _ = cohort('oai')
    info = validate(oai, 'oai', labels, sample=smoke)
    common = dict(protocol_sha256=digest(protocol), config=cfg,
                  oai_manifest=info['manifest_sha256'])
    tests = []
    if args.action in ('test-oai', 'all', 'smoke'):
        tests.append(('oai', oai, labels, protocol['test_ids']))
    if args.action in ('test-most', 'all'):
        most = args.inputs/'most'
        grades, _ = cohort('most', args.h5)
        validate(most, 'most', grades)
        tests.append(('most', most, grades, sorted(grades)))
    folds = [args.fold] if args.fold else range(1, 6)
    if smoke:
        folds = [3]
        available = set(json.loads((oai/'manifest.json').read_text()))
        if not all(available.intersection(keys) for keys in fold_ids(protocol, 3)):
            raise ValueError('Smoke sample needs train, validation and test knees in fold 3')
    destinations = [root/dataset for dataset, *_ in tests]
    if args.action in ('train', 'all', 'smoke'):
        destinations.extend(root/'train'/f'fold{i}' for i in folds)
    for destination in destinations:
        if destination.exists():
            raise FileExistsError(destination)
    if args.action in ('train', 'all', 'smoke'):
        for fold in folds:
            train, val, _ = fold_ids(protocol, fold)
            if smoke:
                train, val = [sorted(available.intersection(keys)) for keys in (train, val)]
            fit(oai, labels, train, val, root/'train'/f'fold{fold}',
                dict(**common, fold=fold), args.workers, args.device)
    for dataset, directory, targets, ids in tests:
        if smoke:
            ids = sorted(available.intersection(ids))
        out = root/dataset
        with TemporaryDirectory(dir=root, prefix=f'.{dataset}-') as temp:
            staging = Path(temp)/dataset
            staging.mkdir()
            scores, hashes = [], []
            for fold in folds:
                model, stats, checksum = restore(root/'train'/f'fold{fold}', dict(**common, fold=fold),
                                                 args.device)
                loader = DataLoader(Knees(directory, ids, targets, stats),
                                    batch_size=cfg['batch_size'], num_workers=args.workers)
                data = predict(model, loader, args.device)
                path = staging/f'test_pred_fold{fold}.npz'
                np.savez_compressed(path, **data)
                if not smoke:
                    read_fold(path, dataset, 'kl')
                scores.append(dict(kl=score(data['true_kl'], data['pred_kl'])))
                hashes.append(checksum)
            write_json(staging/'metrics.json', dict(dataset=dataset, task='kl', checkpoints=hashes,
                                                protocol_sha256=common['protocol_sha256'], folds=scores,
                                                summary=summarize(scores), smoke=smoke))
            staging.rename(out)
        print(out, flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
