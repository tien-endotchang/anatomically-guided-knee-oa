"""Train three seeds per OAI fold and export paired single/ensemble results."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, fold_ids, load_protocol
from kneeoa.environment import record
from kneeoa.evaluation.classification import evaluate, score, summarize
from .dataset import Knees
from .experiment import STUDY, SMOKE, fit, restore, file_hash
from .gradcam import gradcam
from .preprocessing import validate, write_json
from .sources import cohort

SEEDS = (21, 42, 84)
SINGLE = 42
VARIANTS = {'single': (SINGLE,), 'ensemble': SEEDS}


def combine(logits):
    """Use the released DeepKnee predict.py order, without temperature scaling."""
    if tuple(logits) != SEEDS:
        raise ValueError('Expected logits from seeds 21, 42, 84 in order')
    return {'single': logits[SINGLE], 'ensemble': sum(logits.values())}


def paired_batch(models, pair):
    """Calculate both predictions and their own predicted-class Grad-CAMs."""
    with torch.no_grad():
        logits = {s: model(pair) for s, model in models.items()}
        if not all(torch.isfinite(x).all() for x in logits.values()):
            raise ValueError('Non-finite member logits')
        scores = combine(logits)
        targets = {name: z.argmax(1) for name, z in scores.items()}
    maps = {}
    for name, members in VARIANTS.items():
        parts = []
        for seed in members:
            actual, _, heat = gradcam(models[seed], pair, targets[name])
            torch.testing.assert_close(actual, logits[seed], atol=1e-5, rtol=1e-5)
            parts.append(heat)
        # ReLU inside gradcam, then branch-wise mean, then joint scaling at projection.
        maps[name] = torch.stack(parts).mean(0)
    return torch.stack(list(logits.values()), dim=1), maps


def paired_outputs(models, loader, device):
    parts = []
    maps = {name: [] for name in VARIANTS}
    for pair, _ in loader:
        logits, cams = paired_batch(models, pair.to(device))
        parts.append(logits.cpu())
        for name, heat in cams.items():
            maps[name].append(heat.cpu())
    logits = torch.cat(parts)
    return logits, {name: torch.cat(parts).numpy() for name, parts in maps.items()}


def train_fold(root, directory, labels, train, val, common, cfg, workers, device):
    models, hashes, stats = {}, {}, None
    for seed in SEEDS:
        identity = dict(common, config=dict(cfg, seed=seed, stats_seed=SINGLE))
        path = root / f'seed{seed}'
        if not path.exists():
            root.mkdir(parents=True, exist_ok=True)
            # A stopped run leaves only its partial seed in a separate directory.
            tmp = Path(mkdtemp(prefix=f'.partial-{seed}-', dir=root))
            fit(directory, labels, train, val, tmp/'model', identity, workers, device)
            (tmp/'model').rename(path)
            tmp.rmdir()
        model, values, sha = restore(path, identity, device)
        if stats is not None and values != stats:
            raise ValueError('Members must use the same training-fold normalization')
        models[seed], hashes[str(seed)], stats = model.eval(), sha, values
    if len(set(hashes.values())) != 3:
        raise ValueError('Repeated checkpoint')
    return models, stats, hashes


def predict_fold(stage, fold, models, stats, hashes, datasets, cfg, workers, device):
    result = dict(fold=fold, stats=stats, checkpoints=hashes, datasets={})
    for dataset, (directory, labels, ids) in datasets.items():
        loader = DataLoader(Knees(directory, ids, labels, stats), batch_size=cfg['batch_size'],
                            num_workers=workers)
        logits, cams = paired_outputs(models, loader, device)
        z = logits.numpy()
        if z.shape != (len(ids), 3, 5):
            raise ValueError('Unexpected logits shape')
        np.savez_compressed(stage/f'{dataset}.npz', ids=np.asarray(ids), logits=z,
                            single=cams['single'], ensemble=cams['ensemble'])
        result['datasets'][dataset] = dict(knees=len(ids), sha256=file_hash(stage/f'{dataset}.npz'),
                                           manifest=file_hash(directory/'manifest.json'))
        print(f'Fold {fold} {dataset}: {len(ids)} knees, both variants', flush=True)
    write_json(stage/'summary.json', result)


def export(root, fold_records, datasets, protocol_sha, smoke):
    """Rebuild both public-format run trees from the private per-fold artifacts."""
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/'results'
        reports = {}
        for variant, seeds in VARIANTS.items():
            base = stage/variant/'tiulpin2018/kl'
            reports[variant] = {}
            for dataset, (_, labels, ids) in datasets.items():
                out, cam = base/dataset, base/f'gradcam_{dataset}'
                out.mkdir(parents=True)
                cam.mkdir()
                scores, hashes, records = [], [], []
                for item in fold_records:
                    fold = item['fold']
                    with np.load(root/f'fold{fold}'/'outputs'/f'{dataset}.npz') as data:
                        if data['ids'].tolist() != list(ids):
                            raise ValueError('Different prediction cohort')
                        z = torch.from_numpy(data['logits'])
                        heat = data[variant]
                    if z.shape != (len(ids), 3, 5) or not torch.isfinite(z).all():
                        raise ValueError('Invalid member logits')
                    if (heat.shape != (len(ids), 2, 10, 10) or not np.isfinite(heat).all()
                            or heat.min() < 0):
                        raise ValueError('Invalid Grad-CAM')
                    logits = combine(dict(zip(SEEDS, z.unbind(1), strict=True)))[variant]
                    prob = logits.softmax(1).numpy()
                    pred = logits.argmax(1).numpy()
                    truth = np.asarray([labels[k] for k in ids])
                    if not np.isfinite(prob).all() or not np.array_equal(pred, prob.argmax(1)):
                        raise ValueError('Invalid class probabilities')
                    np.savez_compressed(out/f'test_pred_fold{fold}.npz', ids=np.asarray(ids),
                                        true_kl=truth, pred_kl=pred, prob_kl=prob)
                    np.savez_compressed(cam/f'fold{fold}.npz', ids=np.asarray(ids),
                                        target_kl=pred, maps=heat)
                    scores.append(dict(kl=score(truth, pred)))
                    hashes.append({str(s): item['checkpoints'][str(s)] for s in seeds})
                    records.append(dict(fold=fold, stats=item['stats'], checkpoints=hashes[-1],
                                        zero_maps=int((heat.max(axis=(1, 2, 3)) == 0).sum())))
                meta = dict(dataset=dataset, variant=variant, seeds=list(seeds), smoke=smoke,
                            protocol_sha256=protocol_sha, task='kl')
                write_json(cam/'summary.json', dict(**meta, folds=records, layer='branch final ReLU',
                                                    target='predicted KL logit', knees=len(ids)))
                write_json(out/'metrics.json', dict(**meta, folds=scores, checkpoints=hashes,
                                                    summary=summarize(scores)))
                if not smoke:
                    reports[variant][dataset] = evaluate(out, dataset, 'kl', True)
        write_json(stage/'summary.json', dict(protocol_sha256=protocol_sha, smoke=smoke,
                                              folds=fold_records, results=reports))
        stage.rename(root/'results')


def run(root, directory, labels, protocol, info, datasets, cfg, workers, device, *, smoke=False):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'results').exists():
        raise FileExistsError('Results already published. Use a new run directory.')
    available = set(json.loads((directory/'manifest.json').read_text())) if smoke else None
    common = dict(protocol_sha256=digest(protocol), oai_manifest=info['manifest_sha256'],
                  purpose='smoke' if smoke else 'study', loader_workers=workers)
    records = []
    for fold in range(1, 6):
        train, val, _ = fold_ids(protocol, fold)
        if smoke:
            train, val = [sorted(available.intersection(keys)) for keys in (train, val)]
            if not val or {labels[k] for k in train} != set(range(5)):
                raise ValueError(f'Insufficient training or validation data for smoke fold {fold}')
        path = root/f'fold{fold}'
        models, stats, hashes = train_fold(path, directory, labels, train, val, dict(common, fold=fold),
                                           cfg, workers, device)
        output = path/'outputs'
        if not output.exists():
            with TemporaryDirectory(dir=path) as tmp:
                stage = Path(tmp)/'outputs'
                stage.mkdir()
                predict_fold(stage, fold, models, stats, hashes, datasets, cfg, workers, device)
                stage.rename(output)
        item = json.loads((output/'summary.json').read_text())
        if (item['fold'] != fold or item['checkpoints'] != hashes or item['stats'] != stats
                or set(item['datasets']) != set(datasets)):
            raise ValueError('Incompatible fold outputs')
        for name, (cache, _, ids) in datasets.items():
            if item['datasets'][name] != dict(knees=len(ids), sha256=file_hash(output/f'{name}.npz'),
                                              manifest=file_hash(cache/'manifest.json')):
                raise ValueError('Changed inference cache or artifacts')
        records.append(item)
        del models
    export(root, records, datasets, digest(protocol), smoke)
    print(root/'results/summary.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=RUNS/'tiulpin2018/inputs_v1')
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--h5', type=Path, default=os.environ.get('KNEEOA_MOST_H5'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true', help='Five-fold local sample only')
    args = parser.parse_args()
    if args.workers < 0:
        parser.error('--workers must be nonnegative')
    record(args.device, sys.argv[1:])
    protocol = load_protocol()
    labels, _ = cohort('oai')
    oai = args.inputs if args.smoke else args.inputs/'oai'
    info = validate(oai, 'oai', labels, sample=args.smoke)
    ids = protocol['test_ids']
    if args.smoke:
        ids = sorted(set(ids).intersection(json.loads((oai/'manifest.json').read_text())))
        if not ids:
            raise ValueError('Sample must include OAI test knees')
    datasets = {'oai': (oai, labels, ids)}
    if not args.smoke:
        most = args.inputs/'most'
        grades, _ = cohort('most', args.h5)
        validate(most, 'most', grades)
        datasets['most'] = (most, grades, sorted(grades))
    root = args.runs/('scheme_c_smoke' if args.smoke else 'scheme_c')
    run(root, oai, labels, protocol, info, datasets, SMOKE if args.smoke else STUDY,
        args.workers, args.device, smoke=args.smoke)


if __name__ == '__main__':
    os.umask(0o077)
    main()
