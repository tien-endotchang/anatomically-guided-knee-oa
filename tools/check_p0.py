"""Audit frozen P0 predictions and compare both attribution forward paths on the CPU."""
import argparse
from pathlib import Path

import numpy as np
import torch

from kneeoa.data.cv_protocol import load_protocol
from kneeoa.evaluation.classification import evaluate
from kneeoa.explainability.cam import explain, predict_logits
from kneeoa.explainability.perturb import Bag, check_maps, grid
from kneeoa.methods.ours.dataset import KneeMILDataset
from kneeoa.methods.ours.inference_k_fold import load_fold
from kneeoa.methods.ours.p0 import PRIMARY, verify_archive


def check(root, h5):
    torch.set_num_threads(2)
    protocol = load_protocol()
    order = protocol['test_ids']
    labels = dict(protocol['ordered_eligible'])
    pos = np.array([0, len(order) // 2, len(order) - 1])
    ids = [order[i] for i in pos]
    for task, selection in PRIMARY.items():
        path = root / task
        load_protocol(path / 'train/cv_folds.json')
        for cohort in ('oai', 'most'):
            verify_archive(path, task, cohort)
            evaluate(path / cohort, cohort, task, check=True)
        ds = KneeMILDataset(h5, ids, task)
        samples = [ds.load(k) for k in ids]
        np.testing.assert_array_equal([s[1].item() for s in samples], [labels[k] for k in ids])
        patches = torch.stack([s[0] for s in samples])
        raw = patches.squeeze(2).mul(255).byte().float().div(255)
        for f in range(5):
            with np.load(path / 'oai' / f'test_pred_fold{f+1}.npz') as pred:
                np.testing.assert_array_equal(pred['ids'], order)
                np.testing.assert_array_equal(pred['true_kl'], [labels[k] for k in order])
                reference = pred['prob_kl'][pos]
                target = pred['pred_kl'][pos]
            net, tf = load_fold(path / 'train', protocol, f, task, selection, 'cpu')
            x = torch.stack([tf(p) for p in patches]).requires_grad_()
            buffers = [buf.clone() for buf in net.buffers()]
            logits = predict_logits(net, x)
            grad = torch.autograd.grad(logits[0].max(), x)[0]
            if not torch.isfinite(grad).all() or not grad[0].any() or grad[1:].any():
                raise ValueError('Invalid or cross-knee gradient')
            adapter = Bag(dict(ours=root), protocol, task, f+1, 'cpu')
            torch.testing.assert_close((raw[:, :, None] - adapter.mean) / adapter.sd, x)
            clean = explain(net, x, return_details=True)
            scores, heat = adapter.run(raw, [clean['targets']])
            with torch.no_grad():
                single = torch.cat([predict_logits(net, knee[None]) for knee in x])
            for actual in (single, clean['logits']):
                torch.testing.assert_close(actual, logits.detach(), rtol=1e-5, atol=2e-5)
            # Group-normalized Quantus uses a different reduction order. Compare
            # to its existing logit bound and check probabilities against the archive.
            torch.testing.assert_close(adapter.run(raw)[0], scores, rtol=1e-5, atol=2e-5)
            torch.testing.assert_close(scores, logits.detach(), rtol=1e-5, atol=.002)
            np.testing.assert_allclose(scores.softmax(1).numpy(), reference, rtol=1e-5, atol=2e-5)
            np.testing.assert_array_equal(scores.argmax(1).numpy(), target)
            check_maps(grid(heat[:, 0].numpy(), False), clean['maps'].numpy(), False)
            for saved, current in zip(buffers, net.buffers(), strict=True):
                torch.testing.assert_close(saved, current, atol=0, rtol=0)
            proba = logits.detach().softmax(1).numpy()
            np.testing.assert_allclose(proba, reference, rtol=1e-5, atol=2e-5)
            np.testing.assert_array_equal(proba.argmax(1), target)
            print(task, f+1, 'max absolute probability error', abs(proba-reference).max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ours', type=Path, required=True)
    parser.add_argument('--h5', type=Path, required=True)
    args = parser.parse_args()
    check(args.ours, args.h5)
