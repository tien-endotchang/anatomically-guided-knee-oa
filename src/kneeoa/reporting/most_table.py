"""Standalone Table III extension. Omitting Tiulpin produces an explicit draft."""
import argparse
import csv
from pathlib import Path

import numpy as np

from kneeoa.evaluation.classification import METRICS, score, summarize
from kneeoa.evaluation.most_oarsi import ATOL, cohort, validate
from kneeoa.methods.ours.p0 import read, sha

HEADS = ('jsnl', 'jsnm', 'ostl', 'osfl', 'ostm', 'osfm')
MODELS = ('tiulpin2020', 'ours')


def checked_score(y, pred):
    result = score(y, pred)
    # Independent reconstruction from a fixed 4-by-4 count matrix.
    m = np.bincount(4*y.astype(int) + pred, minlength=16).reshape(4, 4)
    a, b = m.sum(1), m.sum(0)
    d = np.subtract.outer(np.arange(4), np.arange(4))**2
    f1 = np.sum(2 * m.diagonal() * a / np.maximum(1, a+b)) / len(y)
    qwk = 1 - len(y) * (m*d).sum() / (np.outer(a, b)*d).sum()
    if not np.allclose([result[k] for k in METRICS], [m.trace()/len(y), f1, qwk],
                       rtol=0, atol=1e-12):
        raise ValueError('Metric discrepancy')
    return result


def local_audit(args, run, ids, labels):
    """Verify one explicitly selected MPS archive and generate aggregate evidence."""
    from kneeoa.methods.tiulpin2020.model import predictions
    from kneeoa.evaluation.most_oarsi import (
        LOCAL_MODE, MOST_MANIFEST, PORTABLE_SHA256, boundary_sample, cpu_comparison,
        kl_diagnostics, read_fold,
    )
    import torch

    root = args.tiulpin2020
    if (sha(root / 'run.json') != args.mps_run_sha256 or run['mode'] != LOCAL_MODE
            or run['device'] != 'mps' or run['manifest'] != MOST_MANIFEST
            or run['protocol'] != PORTABLE_SHA256 or run['atol'] != ATOL
            or run['h5'] != sha(args.h5) or run['labels'] != sha(args.labels)):
        raise ValueError('Unexpected MPS run or inputs')
    reference = args.mps_reference
    metrics = read(reference / 'metrics.json')
    if (metrics['protocol_sha256'] != PORTABLE_SHA256 or metrics['dataset'] != 'most'
            or metrics['task'] != 'kl_oarsi' or len(metrics['checkpoints']) != 5):
        raise ValueError('Unexpected KL reference')
    kl, cpu = [], []
    for i, meta in enumerate(run['folds'], 1):
        path = reference / f'test_pred_fold{i}.npz'
        if meta['reference'] != sha(path) or meta['weights'] != metrics['checkpoints'][i-1]:
            raise ValueError('Archived KL predictions or checkpoints changed')
        read_fold(path, 'most', 'kl_oarsi')
        with np.load(path) as f:
            ref = dict(f)
        with np.load(root / path.name) as f:
            data = dict(f)
        validate(data, ids, labels)
        diff = kl_diagnostics(data, ref, slice(None))
        if diff != meta['replay']:
            raise ValueError('Inconsistent KL diagnostics')
        logits = []
        for member in ('joint_a', 'joint_b'):
            with np.load(root / f'{member}_{i}.npz') as f:
                if not np.array_equal(ids, f['ids']):
                    raise ValueError('Member order changed')
                logits.append({h: torch.from_numpy(f[h]) for h in labels})
        for h, prob in predictions(*logits).items():
            if not np.array_equal(prob.numpy(), data['prob_' + h]):
                raise ValueError('Mean-logit reconstruction differs')
        old = score(labels['kl'], ref['pred_kl'])
        new = score(labels['kl'], data['pred_kl'])
        row = dict(fold=i, n=len(ids), **diff)
        for key in METRICS:
            if abs(old[key] - metrics['folds'][i-1]['kl'][key]) > 1e-12:
                raise ValueError('Archived scores differ')
            row[key + '_cuda_pct'] = 100 * old[key]
            row[key + '_mps_pct'] = 100 * new[key]
            row[key + '_delta_pp'] = 100 * (new[key] - old[key])
        kl.append(row)
        idx, near = boundary_sample(data, ref, labels)
        with np.load((args.cpu_checks or root) / f'private_cpu_{i}.npz') as f:
            cpu.extend(cpu_comparison(i, data, labels, dict(f), idx, near))
    return kl, cpu


def folds(root, model, ids, labels, *, local=None, evidence=None):
    run = read(root / 'run.json')
    files = [root / f'test_pred_fold{i}.npz' for i in range(1, 6)]
    if (run['model'] != model or set(root.glob('test_pred_fold*.npz')) != set(files)
            or len(run['folds']) != 5):
        raise ValueError('Expected five complete folds for the requested model')
    if local is not None:
        if model != 'tiulpin2020' or root != local.tiulpin2020:
            raise ValueError('Local evaluation only applies to the selected Tiulpin archive')
        kl, cpu = local_audit(local, run, ids, labels)
        if evidence is not None:
            evidence.update(kl=kl, cpu=cpu)
    elif run.get('mode') is not None:
        raise ValueError('Local results require explicit MPS verification')
    for i, (path, meta) in enumerate(zip(files, run['folds']), 1):
        if (meta['fold'] != i or meta['prediction'] != sha(path)
                or (local is None and (meta['replay']['changed']
                                       or not 0 <= meta['replay']['max_abs'] <= ATOL))):
            raise ValueError('Invalid fold provenance')
        with np.load(path) as f:
            data = dict(f)
        validate(data, ids, labels)
        scores = {}
        for h in HEADS:
            y = labels[h]
            ok = y != -999
            scores[h] = checked_score(y[ok], data['pred_'+h][ok])
        yield scores


def write(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel(title, rows):
    lines = [r'\multicolumn{8}{l}{\textbf{' + title + r'}}\\[3pt]',
             r'Feature & $n$ & \multicolumn{3}{c}{Tiulpin 2020} & \multicolumn{3}{c}{Ours}\\',
             r'\cline{3-5}\cline{6-8} & & Acc. & F1 & QWK & Acc. & F1 & QWK\\\hline']
    for h in HEADS:
        pair = [rows.get((m, h)) for m in MODELS]
        n = int(pair[1]['n'])
        if pair[0] and int(pair[0]['n']) != n:
            raise ValueError('Inconsistent sample sizes')
        cells = [h.upper(), f'{n:,}']
        for i, row in enumerate(pair):
            for key in ('accuracy', 'weighted_f1', 'qwk'):
                if row is None:
                    cells.append('---')
                    continue
                mean, sd = (float(row[key+s]) for s in ('_pct', '_sd_pct'))
                value = f'{mean:.2f}' + r'\,$\pm$\,' + f'{sd:.2f}'
                if key == 'qwk' and pair[1-i] and mean > float(pair[1-i]['qwk_pct']):
                    value = r'\textbf{' + value + '}'
                cells.append(value)
        lines.append(' & '.join(cells) + r'\\')
    return '\n'.join(lines)


def build(args):
    if bool(args.mps_reference) != bool(args.mps_run_sha256) or (
            (args.cpu_checks or args.mps_reference) and not (args.tiulpin2020 and args.mps_reference)):
        raise ValueError('Local evaluation requires Tiulpin, MPS run SHA-256 and KL reference')
    ids, labels = cohort(args.h5, args.labels)
    with args.oai.open() as stream:
        internal = list(csv.DictReader(stream))
    oai = {(r['model'].split('/')[0], r['head']): r for r in internal}
    if (len(internal) != 12 or set(oai) != {(m, h) for m in MODELS for h in HEADS}
            or any(r['dataset'] != 'oai' or not r['model'].endswith('/kl_oarsi') for r in internal)):
        raise ValueError('Expected original Joint OAI Table III')
    most, detail, diagnostics = {}, [], []
    evidence = {}
    for model in MODELS:
        root = getattr(args, model)
        if root is None:
            continue
        local = args if model == 'tiulpin2020' and args.mps_reference else None
        results = list(folds(root, model, ids, labels, local=local, evidence=evidence))
        summary = summarize(results)
        for h in HEADS:
            y = labels[h]
            y = y[y != -999]
            row = dict(dataset='most', model=model+'/kl_oarsi', head=h, n=len(y))
            for key, metric in zip(('accuracy', 'weighted_f1', 'qwk'), METRICS):
                row[key+'_pct'] = 100 * summary[h][metric]['mean']
                row[key+'_sd_pct'] = 100 * summary[h][metric]['std']
            most[model, h] = row
            for i, values in enumerate(results, 1):
                detail.append(dict(model=model, fold=i, head=h, **values[h]))
            counts = np.bincount(y, minlength=4)
            diagnostics.append(dict(model=model, head=h, missing=len(ids)-len(y),
                                    **{f'grade_{i}': n for i, n in enumerate(counts)},
                                    zero_acc_pct=100*counts[0]/len(y), majority=counts.argmax(),
                                    majority_acc_pct=100*counts.max()/len(y),
                                    qwk_delta_pp=row['qwk_pct']-float(oai[model,h]['qwk_pct'])))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write(out/'Table_III.csv', internal + list(most.values()))
    write(out/'MOST_folds.csv', detail)
    write(out/'diagnostics.csv', diagnostics)
    if args.mps_reference:
        write(out/'KL_replay.csv', evidence['kl'])
        write(out/'CPU_boundary.csv', evidence['cpu'])
    note = '' if args.tiulpin2020 else r'\textbf{Draft.} Dashes indicate pending MOST inference for Tiulpin 2020.'
    if args.mps_reference:
        note = 'Tiulpin 2020 MOST scores use the original frozen checkpoints with Apple MPS inference.'
    tex = r"""\begin{table*}[t]
\centering
\caption{OARSI grading performance on the internal and external test sets}
\label{tab:oarsi-both}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lr*{6}{c}@{}}
\hline
""" + panel('A. OAI internal test', oai) + '\n' + r'\hline\noalign{\vskip 8pt}' + '\n' + panel(
        'B. MOST external test', most) + r"""
\hline
\end{tabular}}
\par\medskip
\begin{minipage}{\linewidth}\footnotesize
Values are five-fold means $\pm$ population SD (\%). Acc. denotes accuracy, F1 is weighted by class support,
and QWK denotes quadratic weighted kappa. All folds evaluate the same test knees within each cohort.
$n$ counts knees with a valid grade for the feature. Bold indicates higher mean QWK within a pair.
""" + note + r"""
\end{minipage}
\end{table*}
"""
    (out/'Table_III.tex').write_text(tex)
    (out/'Review.tex').write_text(r"""\documentclass{article}
\usepackage[paperwidth=9in,paperheight=6in,margin=0.42in]{geometry}
\usepackage{graphicx}
\pagestyle{empty}
\renewcommand{\thetable}{\Roman{table}}
\setcounter{table}{2}
\begin{document}
\input{Table_III}
\end{document}
""")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('h5', 'labels', 'oai', 'ours', 'tiulpin2020', 'out'):
        parser.add_argument('--'+name, type=Path, required=name != 'tiulpin2020')
    parser.add_argument('--mps-reference', type=Path, help='Archived Joint MOST KL directory')
    parser.add_argument('--mps-run-sha256', help='Reviewed Tiulpin run.json digest')
    parser.add_argument('--cpu-checks', type=Path, help='Separate CPU subset directory if needed')
    build(parser.parse_args())
