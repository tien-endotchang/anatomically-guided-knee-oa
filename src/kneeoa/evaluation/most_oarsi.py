"""Inference-only MOST Joint replay. The legacy MOST archive stays KL-only."""
import argparse
from copy import copy
import csv
import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from kneeoa.data.cv_protocol import PORTABLE_SHA256, digest, fold_ids, load_protocol
from kneeoa.evaluation.cohorts import HEADS, MOST_FIELDS, verify
from kneeoa.evaluation.predictions import read_fold
from kneeoa.methods.ours.p0 import read, sha, verify_archive

ATOL = 1e-5
MOST_MANIFEST = '01efc3b1430700b4d8b73ff8c7c503395241618cba5445bee9e4c2935a150fed'
LOCAL_MODE = 'local descriptive comparison'

CODES = ('KL', 'JSM', 'JSL', 'OSFM', 'OSTM', 'OSTL', 'OSFL')


def cohort(h5, csv_path):
    from kneeoa.methods.ours.inference_k_fold import most_ids
    from kneeoa.methods.ours.preprocessing.prepare_most import process_value
    with csv_path.open() as stream:
        entries = list(csv.DictReader(stream))
    source = {row['MOSTID']: row for row in entries}
    if len(entries) != len(source):
        raise ValueError('Duplicate MOSTID')
    ids = most_ids(h5, check_patches=True)
    rows = []
    with h5py.File(h5) as f:
        for key in ids:
            g, side = f[key], key[-1]
            values = [g[field][0] for field in ('kl_grade', *MOST_FIELDS)]
            raw = source[key[:-2]]
            if (g.attrs['side'] != side or g.attrs['is_flipped'] != (side == 'L')
                    or values != [process_value(raw['V0X' + side + c]) for c in CODES]):
                raise ValueError('Baseline labels or laterality differ')
            rows.append(values)
    labels = {}
    for head, y in zip(HEADS, np.asarray(rows).T, strict=True):
        verify('most', head, ids, y)
        if not np.isin(y, range(5) if head == 'kl' else [-999, 8, 9, 0, 1, 2, 3]).all():
            raise ValueError('Invalid grade')
        labels[head] = np.where(np.isin(y, [8, 9]), -999, y)
    return np.asarray(ids), labels


def validate(data, ids, labels):
    expected = {'ids'} | {f'{k}_{h}' for h in HEADS for k in ('true', 'pred', 'prob')}
    if (set(data) != expected or not np.array_equal(data['ids'], ids)
            or ids.ndim != 1 or len(set(ids)) != len(ids)):
        raise ValueError('Invalid schema or knee order')
    for h in HEADS:
        y, p, z = (data[k + '_' + h] for k in ('true', 'prob', 'pred'))
        n = 5 if h == 'kl' else 4
        if (not np.array_equal(y, labels[h]) or y.dtype.kind != 'i'
                or not np.isin(y, list(range(n)) + ([] if h == 'kl' else [-999])).all()
                or p.shape != (len(ids), n) or p.dtype.kind != 'f'
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(1), 1, atol=ATOL, rtol=0)
                or z.dtype.kind not in 'iu' or not np.array_equal(z, p.argmax(1))):
            raise ValueError(f'Invalid {h} data')


def kl_diagnostics(data, ref, indices):
    for key in ('ids', 'true_kl'):
        if not np.array_equal(data[key], ref[key][indices]):
            raise ValueError('KL reference mismatch')
    delta = np.abs(data['prob_kl'] - ref['prob_kl'][indices]).max(axis=1)
    changed = int(np.count_nonzero(data['pred_kl'] != ref['pred_kl'][indices]))
    if not np.isfinite(delta).all():
        raise ValueError('Non-finite KL difference')
    return dict(max_abs=float(delta.max()), changed=changed,
                above_atol=int((delta > ATOL).sum()),
                strict_pass=bool(delta.max() <= ATOL and not changed))


def replay(data, ref, indices):
    result = kl_diagnostics(data, ref, indices)
    if not result['strict_pass']:
        raise ValueError(f'KL mismatch: {result}')
    return dict(max_abs=result['max_abs'], changed=result['changed'])


def boundary_sample(data, ref, labels):
    """Check every KL disagreement and small top-two gap, plus the fixed pilot."""
    selected = set(sample(data['ids'], labels))
    selected.update(np.flatnonzero(data['pred_kl'] != ref['pred_kl']))
    near = {}
    for h, y in labels.items():
        ordered = np.sort(data['prob_' + h], axis=1)
        near[h] = (ordered[:, -1] - ordered[:, -2] <= 0.002) & (y != -999)
        selected.update(np.flatnonzero(near[h]))
    return sorted(selected), near


def cpu_comparison(fold, data, labels, cpu, idx, near):
    validate(cpu, data['ids'][idx], {h: y[idx] for h, y in labels.items()})
    for h, y in labels.items():
        valid = y[idx] != -999
        errors = np.abs(cpu['prob_' + h] - data['prob_' + h][idx]).max(axis=1)
        changes = cpu['pred_' + h] != data['pred_' + h][idx]
        if changes.any() or errors.max() > ATOL:
            raise ValueError(f'CPU stability check failed for fold {fold}, {h}')
        yield dict(fold=fold, head=h, selected=len(idx), valid=int(valid.sum()),
                   near_margin=int(near[h].sum()), max_abs=float(errors[valid].max()),
                   changed=int((changes & valid).sum()), near_changed=int((changes & near[h][idx]).sum()))


def ours(root, h5, fold, device, *, plan=None):
    from kneeoa.methods.ours.inference_k_fold import KneeMILDataset, load_fold, mil_collate_fn
    train = root / 'train'
    protocol = load_protocol(train / 'cv_folds.json')
    if plan is None:
        model, transform = load_fold(train, protocol, fold - 1, 'kl_oarsi', 'avg', device)
    else:
        from kneeoa.methods.ours.p0_study import selected_model
        model, transform = selected_model(train, plan, protocol, fold, device)
    if any(layer.training for layer in model.modules()):
        raise ValueError('Expected evaluation mode')

    @torch.inference_mode()
    def predict(keys, batch, *, save_to=None):
        # MOST aux_feature is empty. Labels come from the verified named fields.
        ds = KneeMILDataset(h5, keys, 'kl', transform)
        chunks = []
        for bags, _, names, _ in torch.utils.data.DataLoader(
                ds, batch_size=batch, collate_fn=mil_collate_fn):
            outputs = model([bag.to(device) for bag in bags])[0]
            if set(outputs) != set(HEADS):
                raise ValueError('Missing Joint outputs')
            chunks.append({h: z for h, z in outputs.items()})
        logits = {h: torch.cat([c[h] for c in chunks]) for h in HEADS}
        if save_to is not None:
            seed = plan['seed'] if plan else 42
            save_member(save_to, f's{seed}', fold, keys, logits)
        return {h: z.softmax(1).cpu() for h, z in logits.items()}
    return predict


def save_member(directory, member, fold, ids, logits):
    if set(logits) != set(HEADS) or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected seven heads and unique knees")
    arrays = {h: z.cpu().numpy() for h, z in logits.items()}
    for h, z in arrays.items():
        if z.shape != (len(ids), 5 if h == 'kl' else 4) or not np.isfinite(z).all():
            raise ValueError(f"Invalid member logits for {h}")
    dest = directory / f'{member}_{fold}.npz'
    with dest.open('xb') as stream:
        np.savez_compressed(stream, ids=ids, **arrays)


PAPER_SEEDS = "b8f505df5cd2c4af94e091b62f180dac0ba225f094a3039567fbeacb4cbdb7ea"


def match_paper(directory, output, fold):
    """Compare the full CPU seven-head arrays, including every raw KL logit."""
    for seed in (21, 42, 84):
        name = f"s{seed}_{fold}.npz"
        with np.load(directory / name) as expected, np.load(output / name) as actual:
            for h in ("ids", *HEADS):
                if actual[h].dtype != expected[h].dtype or not np.array_equal(actual[h], expected[h]):
                    raise ValueError(f"Changed paper member {seed}, fold {fold}, head {h}")


def extra_members(root, h5, fold, device, ids, labels, output, *, paper=None):
    from kneeoa.methods.ours import p0_ensemble, p0_study
    checks = {}
    for plan in p0_ensemble.plans():
        if plan["task"] != "kl_oarsi":
            continue
        folder = p0_study.verify_training(root, plan, load_protocol())
        predict = ours(folder.parent, h5, fold, device, plan=plan)
        data = arrays(ids, labels, predict(ids, 16, save_to=output))
        path = root / f"results/seed{plan['seed']}/ours/kl_oarsi/most/test_pred_fold{fold}.npz"
        with np.load(path, allow_pickle=False) as archive:
            check = kl_diagnostics(data, archive, slice(None))
            if check["changed"] or (not paper and not check["strict_pass"]):
                raise ValueError(f"Seed KL mismatch: {check}")
            checks[str(plan["seed"])] = check
    if paper:
        match_paper(paper, output, fold)
    return checks


def sample(ids, labels):
    selected = {np.flatnonzero(y == v)[0] for y in labels.values() for v in np.unique(y)}
    selected.update(next(i for i, k in enumerate(ids) if k.endswith(s)) for s in ('_L', '_R'))
    return sorted(selected)


def arrays(ids, labels, probs):
    if set(probs) != set(HEADS):
        raise ValueError('Unexpected heads')
    data = {'ids': ids}
    for h in HEADS:
        p = probs[h].numpy()
        data['true_' + h] = labels[h]
        data['prob_' + h] = p
        data['pred_' + h] = p.argmax(1)
    validate(data, ids, labels)
    return data


def run(args):
    if args.local_mps and (args.model != 'tiulpin2020' or args.device != 'mps'):
        raise ValueError('--local-mps is confined to Tiulpin 2020 on MPS')
    compare = kl_diagnostics if args.local_mps else replay
    paper = getattr(args, "paper_members", None)
    if paper and (args.refit or args.device != "cpu" or not args.extra_seeds or
                  digest({p.name: sha(p) for p in paper.glob("s*_*.npz")}) != PAPER_SEEDS):
        raise ValueError("Expected the locked CPU seven-head export and additional seeds")
    start = time.monotonic()
    torch.set_num_threads(4)
    ids, labels = cohort(args.h5, args.labels)
    info = dict(model=args.model, device=args.device, python=platform.python_version(),
                torch=str(torch.__version__), numpy=np.__version__, code=sha(Path(__file__)),
                h5=sha(args.h5), labels=sha(args.labels), protocol=PORTABLE_SHA256,
                atol=ATOL, folds=[])
    if paper:
        info['paper_members'] = PAPER_SEEDS
    if args.model == 'ours':
        if args.refit:
            from kneeoa.refits import verified, task_root, plan_for
            if args.root.resolve() != task_root(args.refit, 'kl_oarsi').resolve():
                raise ValueError('Unexpected joint refit directory')
            verified(args.refit, 'kl_oarsi', 'most')
        else:
            verify_archive(args.root, 'kl_oarsi', 'most')
        ref_dir = args.root / 'most'
    else:
        ref_dir = args.root / 'kl_oarsi/most'
        info['manifest'] = check_cache(args.cache, ids, labels, refit=bool(args.refit))
    if args.local_mps:
        info.update(mode=LOCAL_MODE, system=platform.platform())
    args.out.mkdir(parents=True, exist_ok=False)
    for fold in range(1, 6):
        name = f'test_pred_fold{fold}.npz'
        ref_file = ref_dir / name
        read_fold(ref_file, 'most', 'kl_oarsi')
        with np.load(ref_file) as archive:
            ref = dict(archive)
        if args.model == 'ours':
            weights = [sha(args.root / 'train' / f'best_model_avg_kappa_fold{fold}.pth')]
            predict = ours(args.root, args.h5, fold, args.device,
                           plan=plan_for('kl_oarsi') if args.refit else None)
        else:
            predict, weights = tiulpin(args, fold, ids, labels)
        idx = sample(ids, labels)
        subset = {h: y[idx] for h, y in labels.items()}
        pilot = arrays(ids[idx], subset, predict(ids[idx], 16))
        check = compare(pilot, ref, idx)
        singleton = arrays(ids[idx], subset, predict(ids[idx], 1))
        check['batch_max'] = max(float(abs(pilot['prob_'+h] - singleton['prob_'+h]).max())
                                 for h in HEADS)
        if check['batch_max'] > ATOL or any(not np.array_equal(
                pilot['pred_'+h], singleton['pred_'+h]) for h in HEADS):
            raise ValueError(f'Batch dependence: {check}')
        print(fold, 'pilot', len(idx), check, flush=True)
        if args.local_mps:
            data = arrays(ids, labels, predict(ids, 32, save_to=args.out))
            idx, near = boundary_sample(data, ref, labels)
            cpu_args = copy(args)
            cpu_args.device = 'cpu'
            cpu_predict, _ = tiulpin(cpu_args, fold, ids, labels)
            cpu = arrays(ids[idx], {h: y[idx] for h, y in labels.items()}, cpu_predict(ids[idx], 1))
            check['cpu'] = list(cpu_comparison(fold, data, labels, cpu, idx, near))
            np.savez_compressed(args.out / f'private_cpu_{fold}.npz', **cpu)
        else:
            data = arrays(ids, labels, predict(ids, 16 if args.model == 'ours' else 32,
                                               save_to=args.out if args.model != 'ours' or args.extra_seeds else None))
        if args.model == 'ours' and args.extra_seeds:
            check["extra_kl"] = extra_members(args.extra_seeds, args.h5, fold, args.device,
                                              ids, labels, args.out, paper=paper)
        members = {p.name: sha(p) for p in args.out.glob(f'*_{fold}.npz')
                   if p.stem.split('_')[0] in ('s21','s42','s84','joint')}
        result = compare(data, ref, slice(None))
        np.savez_compressed(args.out / name, **data)
        info['folds'].append(dict(fold=fold, weights=weights, reference=sha(ref_file),
                                  pilot=check, replay=result, prediction=sha(args.out / name), members=members))
        print(fold, result, flush=True)
    info['seconds'] = time.monotonic() - start
    (args.out / 'run.json').write_text(json.dumps(info, indent=2, allow_nan=False))


def check_cache(cache, ids, labels, *, refit=False):
    from kneeoa.methods.tiulpin2020.preprocessing import validate as validate_cache
    summary = validate_cache(cache, 'most', dict(zip(ids, labels['kl'], strict=True)))
    if not refit and summary['manifest_sha256'] != MOST_MANIFEST:
        raise ValueError('Expected the original complete MOST ROI cache')
    return summary['manifest_sha256']


def tiulpin(args, fold, ids, labels):
    from kneeoa.methods.tiulpin2020.experiment import infer
    from kneeoa.methods.tiulpin2020.model import CONFIGS, WEIGHTS, predictions
    tr, va, _ = fold_ids(load_protocol(), fold)
    expected = read(args.root / 'kl_oarsi/most/metrics.json')['checkpoints'][fold-1]
    members = []
    for config, checksum in zip(('joint_a', 'joint_b'), expected, strict=True):
        folder = args.root / config / 'train' / f'fold{fold}'
        record = read(folder / 'training.json')
        identity = record['identity']
        if (record['sha256'] != checksum or identity != dict(
                config=config, train=digest(tr), validation=digest(va),
                stats=identity['stats'], protocol_sha256=PORTABLE_SHA256,
                imagenet=WEIGHTS[CONFIGS[config]], smoke=False, seed=42)):
            raise ValueError('Incorrect Joint member or fold')
        members.append((folder, record))
    if members[0][1]['identity']['stats'] != members[1][1]['identity']['stats']:
        raise ValueError('Inconsistent normalization')
    targets = dict(zip(ids, np.column_stack([labels[h] for h in HEADS]), strict=True))

    def predict(keys, batch, *, save_to=None):
        logits = [infer(folder, record, args.cache, keys, targets, args.device, 0,
                        batch_size=batch) for folder, record in members]
        if save_to is not None:
            for (folder, _), z in zip(members, logits, strict=True):
                member = folder.parents[1].name
                save_member(save_to, member, fold, keys, z)
        return predictions(*logits)
    return predict, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['ours', 'tiulpin2020'])
    for field in ('root', 'h5', 'labels', 'out'):
        parser.add_argument('--' + field, required=True, type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--local-mps', action='store_true',
                        help='Record CUDA KL differences and verify selected predictions on CPU')
    parser.add_argument('--paper-members', type=Path, help='Require exact locked CPU arrays for all 15 members')
    parser.add_argument('--extra-seeds', type=Path, help='Ours ensemble training root. Export all three seed logits.')
    parser.add_argument('--refit', type=Path, help='New seed-42 P0 study root for independent reproduction')
    args = parser.parse_args()
    if args.extra_seeds and args.model != 'ours':
        parser.error('--extra-seeds is for Ours only')
    if args.refit and args.model == 'ours' and not args.extra_seeds:
        parser.error('Include --extra-seeds to export all refit members')
    if args.model == 'tiulpin2020' and not args.cache:
        parser.error('Tiulpin requires --cache')
    run(args)


if __name__ == '__main__':
    main()
