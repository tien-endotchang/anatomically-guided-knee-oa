"""Load the validation-selected P0 and Scheme C checkpoints for attribution."""
import json

import torch

from kneeoa.data.cv_protocol import digest
from kneeoa.methods.ours.inference_k_fold import load_fold
from kneeoa.methods.ours.model import checkpoint_selection
from kneeoa.methods.tiulpin2018.experiment import STUDY, restore


def load_ours(train, protocol, task, fold, device, selection, bn):
    """P-series must supply its matching loader and completed inference artifacts."""
    from kneeoa.refits import active_root, load_selected
    if active_root() is not None:
        return load_selected(train, protocol, task, fold, device, selection, bn)
    file = f'best_model_{selection}_kappa_fold{fold}.pth'
    meta = json.loads((train / (file + '.json')).read_text())
    done = json.loads((train / f'training_complete_fold{fold}.json').read_text())
    report = json.loads((train.parent / 'oai/metrics.json').read_text())
    if (report['selection'] != selection or report['checkpoints'][fold-1]['file'] != file
            or any(r.get('eval_bn', 'running') != bn for r in (meta, done))):
        raise ValueError('BN mode or checkpoint selection conflicts with archived inference')
    net, transform = load_fold(train, protocol, fold-1, task, selection, device,
                               allow_alternative=selection != checkpoint_selection(task))
    layers = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if not layers or any(getattr(m, 'eval_bn', 'running') != bn for m in layers):
        raise ValueError('Loaded network does not implement requested BN mode')
    return net, transform


def load_ensemble(scheme, protocol, fold, device):
    root = scheme / f'fold{fold}'
    meta = json.loads((root / 'outputs/summary.json').read_text())
    report = json.loads((scheme / 'results/ensemble/tiulpin2018/kl/oai/metrics.json').read_text())
    if (meta['fold'] != fold or report['protocol_sha256'] != digest(protocol)
            or report['checkpoints'][fold-1] != meta['checkpoints']
            or len(set(meta['checkpoints'].values())) != 3):
        raise ValueError('Inconsistent Scheme C checkpoint records')
    nets = []
    for seed in (21, 42, 84):
        identity = dict(fold=fold, protocol_sha256=digest(protocol), purpose='study',
                        config=dict(STUDY, seed=seed, stats_seed=42))
        net, stats, sha = restore(root / f'seed{seed}', identity, device)
        if stats != meta['stats'] or sha != meta['checkpoints'][str(seed)]:
            raise ValueError('Wrong Scheme C member or training statistics')
        nets.append(net.eval() if device != 'cpu' else net.eval().to(memory_format=torch.channels_last))
    return nets, meta['stats']
