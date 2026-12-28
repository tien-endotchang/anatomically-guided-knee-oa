"""Recompute the study metrics from per-fold predictions, without loading models."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.reporting.classification import write_reports
from .predictions import read_fold

MODELS = ('hcgn/kl', 'densenet_drs/antonycnn/kl', 'densenet_drs/densenet121_drs/kl',
          'tiulpin2018/kl', 'tiulpin2020/kl', 'tiulpin2020/kl_oarsi', 'ours/kl', 'ours/kl_oarsi')
# Scored on request with --models, not part of the eight Table II configurations.
EXTRA_MODELS = ('densenet_drs/densenet121/kl',)
METRICS = ('acc', 'f1', 'kappa')


def score(y, pred):
    return dict(n=len(y), acc=float(accuracy_score(y, pred)),
                f1=float(f1_score(y, pred, average='weighted', zero_division=0)),
                kappa=float(cohen_kappa_score(y, pred, weights='quadratic')))


def summarize(folds):
    summary = {}
    for head in folds[0]:
        summary[head] = {}
        for metric in METRICS:
            values = [fold[head][metric] for fold in folds]
            summary[head][metric] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=0)))
    return summary


def compare(actual, reference, key=''):
    if isinstance(actual, dict):
        if actual.keys() != reference.keys():
            raise ValueError(f'{key}: different fields')
        return [delta for k in actual for delta in compare(actual[k], reference[k], f'{key}/{k}')]
    if isinstance(actual, list):
        return [delta for i, (a, b) in enumerate(zip(actual, reference, strict=True), 1)
                for delta in compare(a, b, f'{key}/{i}')]
    delta = abs(actual - reference)
    if not delta <= 1e-12:
        raise ValueError(f'{key}: recomputed {actual}, recorded {reference}')
    return [delta]


def evaluate(directory, dataset, task, check):
    paths = [directory / f'test_pred_fold{i}.npz' for i in range(1, 6)]
    if set(directory.glob('test_pred_fold*.npz')) != set(paths):
        raise ValueError(f'{directory}: expected exactly folds 1 through 5')
    folds = []
    matrix = np.zeros((5, 5), dtype=int)
    for path in paths:
        pairs = read_fold(path, dataset, task)
        folds.append({head: score(*pair) for head, pair in pairs.items()})
        matrix += confusion_matrix(*pairs['kl'], labels=range(5))
    result = dict(folds=folds, summary=summarize(folds))
    metadata = directory / 'metrics.json'
    if check or metadata.exists():
        reference = json.loads(metadata.read_text())
        if (reference['dataset'] != dataset or reference['task'] != task
                or reference['protocol_sha256'] != PORTABLE_SHA256):
            raise ValueError(f'{directory}: dataset, task or OAI split mismatch')
    if check:
        errors = compare(result, {k: reference[k] for k in result}, str(directory))
        result['verification'] = dict(values=len(errors), max_absolute_error=max(errors))
        print(directory, result['verification'])
        if 'checkpoints' in reference:
            result['checkpoints'] = reference['checkpoints']
    if dataset == 'oai':
        result['confusion'] = (matrix / matrix.sum(axis=1, keepdims=True)).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--out', type=Path, default=RUNS / 'evaluation/classification')
    parser.add_argument('--models', nargs='+', choices=MODELS + EXTRA_MODELS, default=MODELS)
    parser.add_argument('--datasets', nargs='+', choices=('oai', 'most'), default=('oai', 'most'))
    parser.add_argument('--check', action='store_true', help='Compare against each original metrics.json')
    args = parser.parse_args()
    results = {}
    for model in args.models:
        results[model] = {}
        for dataset in args.datasets:
            results[model][dataset] = evaluate(args.runs / model / dataset, dataset,
                                               model.split('/')[-1], args.check)
        if args.check and len(results[model]) == 2:
            oai, most = results[model]['oai'], results[model]['most']
            if oai.get('checkpoints') != most.get('checkpoints'):
                raise ValueError(f'{model}: different checkpoint records on OAI and MOST')
    write_reports(args.out, results)
    print(args.out)


if __name__ == '__main__':
    main()
