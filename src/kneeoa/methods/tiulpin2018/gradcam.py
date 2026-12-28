"""Per-fold KL Grad-CAM for Tiulpin 2018 and projection to the source radiograph."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, load_protocol
from kneeoa.evaluation.predictions import read_fold
from .dataset import Knees
from .experiment import SMOKE, STUDY, restore
from .preprocessing import validate, write_json
from .sources import cohort


@torch.enable_grad()
def gradcam(model, pair, targets=None):
    """Explain one logit per knee. Return logits, classes and N x 2 x 10 x 10 maps."""
    if model.training:
        raise ValueError('Grad-CAM requires model.eval()')
    logits, features = model(pair.detach().requires_grad_(True), return_maps=True)
    if targets is None:
        targets = logits.argmax(1)
    targets = torch.as_tensor(targets, device=logits.device)
    if targets.shape != (len(pair),) or targets.dtype != torch.long:
        raise ValueError('Expected one integer class per knee')
    if ((targets < 0) | (targets >= logits.size(1))).any():
        raise ValueError('Invalid KL class')
    score = logits.gather(1, targets[:, None]).sum()
    gradients = torch.autograd.grad(score, features)
    # The shared branch runs twice. Keep each activation paired with its own gradient.
    maps = []
    for activation, gradient in zip(features, gradients, strict=True):
        weights = gradient.mean((-2, -1), keepdim=True)
        maps.append((weights * activation.detach()).sum(1).relu())
    return logits.detach(), targets, torch.stack(maps, dim=1)


# Same edge taper as DeepKnee's 7-pixel border and 14 x 14 mean filter.
_EDGE = cv2.blur(np.pad(np.ones((128, 128)), 7), (14, 14))[7:-7, 7:-7]


def roi_heatmap(maps, *, edge_taper=False):
    """Restore the canonical 350 x 350 knee. Use edge taper for display only."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.shape != (2, 10, 10) or not np.isfinite(maps).all() or maps.min() < 0:
        raise ValueError('Invalid Grad-CAM pair')
    heat = np.zeros((350, 350), np.float32)
    # Undo the second patch mirror before tapering. Add the 25-pixel crop offset.
    for x, branch in ((25, maps[0]), (197, maps[1, :, ::-1])):
        patch = cv2.resize(branch, (128, 128), interpolation=cv2.INTER_LINEAR)
        heat[125:253, x:x+128] = patch * _EDGE if edge_taper else patch
    peak = heat.max()
    if peak > 0:
        heat /= peak
    return heat


def source_heatmap(maps, geometry, *, edge_taper=False):
    """Undo left-knee canonicalization, resize and discard padded pixels."""
    h, w = geometry['image_shape']
    x0, y0, x1, y1 = geometry['box_xyxy']
    left, top, right, bottom = geometry['pad_ltrb']
    if ([left, top, right, bottom] != [max(0, -x0), max(0, -y0), max(0, x1-w), max(0, y1-h)]
            or min(w, x1) <= max(0, x0) or min(h, y1) <= max(0, y0)):
        raise ValueError('Invalid source geometry')
    heat = roi_heatmap(maps, edge_taper=edge_taper)
    if geometry['flipped']:
        heat = heat[:, ::-1]
    patch = cv2.resize(heat, (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
    result = np.zeros((h, w), np.float32)
    result[y0+top:y1-bottom, x0+left:x1-right] = patch[top:y1-y0-bottom, left:x1-x0-right]
    return result


def explain_fold(model, loader, device, prediction, smoke):
    if not smoke:
        read_fold(prediction, 'oai', 'kl')
    with np.load(prediction, allow_pickle=False) as data:
        ids, prob, pred = data['ids'], data['prob_kl'], data['pred_kl']
        if (ids.tolist() != list(loader.dataset.ids)
                or data['true_kl'].tolist() != [loader.dataset.labels[k] for k in ids]):
            raise ValueError('Prediction IDs or labels differ from OAI inputs')
    outputs = []
    model.eval()
    start = 0
    for pair, _ in loader:
        logits, classes, maps = gradcam(model, pair.to(device))
        stop = start + len(pair)
        if (not np.array_equal(classes.cpu().numpy(), pred[start:stop])
                or not np.allclose(logits.softmax(1).cpu().numpy(), prob[start:stop],
                                   atol=1e-5, rtol=1e-5)):
            raise ValueError('Grad-CAM forward differs from saved inference')
        outputs.append(maps.cpu().numpy())
        start = stop
    result = np.concatenate(outputs)
    if result.shape != (len(ids), 2, 10, 10) or not np.isfinite(result).all():
        raise ValueError('Invalid Grad-CAM output')
    return dict(ids=ids, target_kl=pred, maps=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=RUNS/'tiulpin2018/inputs_v1')
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='Use the isolated fold 3 sample')
    args = parser.parse_args()
    smoke = args.smoke
    root = args.runs/'tiulpin2018'/('smoke' if smoke else 'kl')
    out = root/'gradcam_oai'
    if out.exists():
        raise FileExistsError(out)
    cache = args.inputs if smoke else args.inputs/'oai'
    protocol = load_protocol()
    labels, _ = cohort('oai')
    info = validate(cache, 'oai', labels, sample=smoke)
    ids = protocol['test_ids']
    if smoke:
        ids = sorted(set(ids).intersection(json.loads((cache/'manifest.json').read_text())))
    cfg = SMOKE if smoke else STUDY
    folds = [3] if smoke else list(range(1, 6))
    identity = dict(config=cfg, protocol_sha256=digest(protocol), oai_manifest=info['manifest_sha256'])
    reference = json.loads((root/'oai/metrics.json').read_text())
    if (reference['dataset'] != 'oai' or reference['task'] != 'kl' or reference['smoke'] != smoke
            or reference['protocol_sha256'] != digest(protocol)
            or len(reference['checkpoints']) != len(folds)):
        raise ValueError('Incompatible inference run')
    summary = dict(**identity, target='predicted KL logit', layer='branch final ReLU',
                   smoke=smoke, knees=len(ids), folds=[])
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/out.name
        stage.mkdir()
        for fold, expected in zip(folds, reference['checkpoints'], strict=True):
            model, stats, sha = restore(root/'train'/f'fold{fold}', dict(identity, fold=fold), args.device)
            if sha != expected:
                raise ValueError(f'Fold {fold} checkpoint differs from OAI inference')
            loader = DataLoader(Knees(cache, ids, labels, stats), batch_size=cfg['batch_size'],
                                num_workers=args.workers)
            data = explain_fold(model, loader, args.device, root/'oai'/f'test_pred_fold{fold}.npz', smoke)
            np.savez_compressed(stage/f'fold{fold}.npz', **data)
            zeros = int((data['maps'].max(axis=(1, 2, 3)) == 0).sum())
            summary['folds'].append(dict(fold=fold, sha256=sha, stats=stats, zero_maps=zeros))
            print(f'Fold {fold}: {len(ids)} maps, {zeros} all-zero', flush=True)
        write_json(stage/'summary.json', summary)
        stage.rename(out)
    print(out)


if __name__ == '__main__':
    os.umask(0o077)
    main()
