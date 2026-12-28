"""Bind the reviewed Joint MOST report to the original KL and OAI archives."""
import csv
import shutil

from kneeoa.data.cv_protocol import PORTABLE_SHA256
from kneeoa.methods.ours.p0 import read, sha

# Reviewed aggregate outputs from most_table, including the MPS audit.
REPORT = {
    'Table_III.csv': '4546cd8f88a5714fd3c93a5f52a99529af61ad92e538997fb4eb7d8069d12036',
    'Table_III.tex': 'bff95a40e4901219dd1bab8f915fd58de4f3043253e8730521ef7f04eb624cc5',
    'MOST_folds.csv': 'ad1e30fabc016f4ddec8b6e6fb0dc452a43f0484504b1423942ec42a8b182f5a',
    'diagnostics.csv': '1f23540feec3a4c0b29b3f77e0c36c9f63c90ab78ba477e31191f3c71b345dea',
    'KL_replay.csv': '23d24c5d69de9ebc93d5b26a8744b36528a5432f1248fbf574914a377e879e3c',
    'CPU_boundary.csv': '80ab0f654132766fc3fe6f19aaf104b265e9369afbc631b552e1233cf408fa52',
}
RUNS = {
    'ours': 'b59a12d69d128b1de8b8329f02095882e308c0dc9e84446e3a180148207f1b6a',
    'tiulpin2020': 'e0d5553d42be44a002541df33dd2d0ef4df38b24561bc5a6343aec5b39db74bd',
}


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def integrate(roots, out, hashes, most_sha):
    """Check every source before replacing the generated OAI-only table."""
    table = roots['table']
    verified = {}
    for name, expected in REPORT.items():
        if sha(table / name) != expected:
            raise ValueError(f'Unexpected MOST OARSI report file: {name}')
        verified[name] = expected

    labels = set()
    for model, expected in RUNS.items():
        root = roots[model]
        if sha(root / 'run.json') != expected:
            raise ValueError(f'Unexpected MOST OARSI run: {model}')
        verified[f'{model}/run.json'] = expected
        run = read(root / 'run.json')
        if run['h5'] != most_sha or run['protocol'] != PORTABLE_SHA256:
            raise ValueError('MOST cohort or protocol changed')
        labels.add(run['labels'])
        for i, fold in enumerate(run['folds'], 1):
            name = f'test_pred_fold{i}.npz'
            if (fold['reference'] != hashes[f'{model}/kl_oarsi/most/{name}']
                    or fold['prediction'] != sha(root / name)):
                raise ValueError(f'MOST prediction or KL reference changed: {model}/{i}')
            verified[f'{model}/{name}'] = fold['prediction']
    if len(labels) != 1:
        raise ValueError('MOST label sources differ')
    verified['labels'] = labels.pop()

    original = out / 'csv/Table_III.csv'
    combined = rows(table / 'Table_III.csv')
    if (len(combined) != 24 or rows(original) != combined[:12]
            or any(row['dataset'] != 'most' for row in combined[12:])):
        raise ValueError('Expected matching OAI panel and complete MOST panel')
    for folder, ext in [('csv', 'csv'), ('tables', 'tex')]:
        target = out / folder / f'Table_III.{ext}'
        target.rename(target.with_name(f'Table_III_OAI.{ext}'))
        shutil.copyfile(table / target.name, target)
    for name in ('MOST_folds.csv', 'diagnostics.csv', 'KL_replay.csv', 'CPU_boundary.csv'):
        shutil.copyfile(table / name, out / 'statistics' / name)
    hashes.update({'most_oarsi/' + k: v for k, v in verified.items()})
    replay = rows(table / 'KL_replay.csv')
    return dict(ours='cpu', tiulpin2020='mps', kl_reference='archived CUDA',
                strict_kl_replay=all(r['strict_pass'] == 'True' for r in replay),
                kl_changes=sum(int(r['changed']) for r in replay))
