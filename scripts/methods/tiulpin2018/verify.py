"""Check server preparation records or recompute both sets of study metrics."""
from pathlib import Path
import json
import os
import sys
from kneeoa.config import RUNS
from kneeoa.data.cv_protocol import digest, load_protocol
from kneeoa.evaluation.classification import evaluate

root = Path(os.environ['JOB'])
protocol = digest(load_protocol())
revision = os.environ['KNEEOA_REVISION']
if sys.argv[1] == 'ready':
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check allocation and PY.')
    for stage in ['oai', 'most', 'gpu']:
        dataset = 'most' if stage == 'most' else 'oai'
        report = json.loads((root/f'{stage}_summary.json').read_text())
        cache = json.loads((root/'inputs'/dataset/'summary.json').read_text())
        if (report['stage'] != stage or report['protocol'] != protocol or report['source'] != revision
                or report['cache'] != cache or cache['sample'] or cache['dataset'] != dataset):
            raise ValueError(f'Check {stage} preparation and GPU smoke records')
        if stage == 'gpu' and report['smoke']['device'] != 'cuda':
            raise ValueError('Missing GPU smoke test')
    if report['smoke']['seeds'] != [21,42,84] or report['smoke']['workers'] != int(os.environ['WORKERS']):
        raise ValueError('Unexpected GPU smoke settings')
elif sys.argv[1] == 'scores':
    import numpy as np
    from kneeoa.methods.tiulpin2018.experiment import file_hash
    run = RUNS/'scheme_c'
    final = run/'results'
    info = json.loads((final/'summary.json').read_text())
    if info['smoke'] or info['protocol_sha256'] != protocol or len(info['folds']) != 5:
        raise ValueError('Unexpected study protocol')
    results = {}
    for variant, seeds in [('single', ['42']), ('ensemble', ['21','42','84'])]:
        base = final/variant/'tiulpin2018/kl'
        results[variant] = {}
        for dataset, n in [('oai',1794), ('most',5376)]:
            scores = evaluate(base/dataset, dataset, 'kl', True)
            results[variant][dataset] = scores
            cam = base/f'gradcam_{dataset}'
            meta = json.loads((cam/'summary.json').read_text())
            if len(scores['checkpoints']) != 5 or meta['seeds'] != list(map(int,seeds)):
                raise ValueError('Missing checkpoints or unexpected seeds')
            for i, item in enumerate(info['folds'],1):
                path = run/f'fold{i}'
                hashes = {s:file_hash(path/f'seed{s}'/'best.pt') for s in seeds}
                raw = path/'outputs'/f'{dataset}.npz'
                if (item['fold'] != i or item['datasets'][dataset]['sha256'] != file_hash(raw)
                        or hashes != scores['checkpoints'][i-1]
                        or hashes != meta['folds'][i-1]['checkpoints']
                        or any(item['checkpoints'][s] != hashes[s] for s in seeds)):
                    raise ValueError('Checkpoint or output mismatch')
                with np.load(raw) as data, np.load(cam/f'fold{i}.npz') as heat, \
                        np.load(base/dataset/f'test_pred_fold{i}.npz') as pred:
                    z = data['logits']
                    if z.shape != (n,3,5) or not np.isfinite(z).all():
                        raise ValueError('Invalid member logits')
                    x = z[:,1] if variant == 'single' else z.sum(1)
                    prob = np.exp(x - x.max(1,keepdims=True))
                    prob /= prob.sum(1,keepdims=True)
                    np.testing.assert_allclose(prob,pred['prob_kl'],rtol=1e-5,atol=1e-7)
                    maps = heat['maps']
                    if (maps.shape != (n,2,10,10) or not np.isfinite(maps).all() or maps.min() < 0
                            or not np.array_equal(data['ids'],pred['ids'])
                            or not np.array_equal(heat['ids'],pred['ids'])
                            or not np.array_equal(heat['target_kl'],pred['pred_kl'])
                            or not np.array_equal(maps,data[variant])):
                        raise ValueError('Invalid Grad-CAM alignment')
    path = root/'study_summary.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(source=revision,protocol=protocol,results=results),
                              indent=2,allow_nan=False))
    tmp.replace(path)
    print('Verified predictions, maps and metrics:', path)
