"""Run the actual OAI CLI on the 14 local bilateral DICOMs. No formal scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import h5py
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from kneeoa.data.cv_protocol import digest, load_protocol
from kneeoa.data.generate_cv_folds import generate_protocol


def run(module, *args):
    print(module, args[1] if args[0] == '--task' else '', flush=True)
    with (out/'run.log').open('a') as log:
        env = dict(os.environ, OMP_NUM_THREADS='2')
        env.pop('PYTHONPATH', None)
        subprocess.run([sys.executable, '-m', 'kneeoa.methods.ours.' + module, *args],
                       cwd=ROOT/'src', env=env,
                       stdout=log, stderr=log, check=True)


def split():
    with h5py.File(h5) as hf:
        patients = sorted(hf['patient_ids_order'].asstr()[:])
        assert len(set(patients)) == len(patients) == 14
        assert all(hf[p+s]['patches'].shape == (41, 16, 16, 1)
                   for p in patients for s in ('_L', '_R'))
    pool, test = train_test_split(patients, test_size=3, random_state=42)
    train, val = train_test_split(pool, test_size=3, random_state=42)
    ref = {part: [p+s for p in sorted(ids) for s in ('_L', '_R')]
           for part, ids in [('train', train), ('val', val), ('test', test)]}
    path = out/'splits.json'
    path.write_text(json.dumps(ref, indent=2))
    manifest = generate_protocol(h5, path, excluded_ids=[])
    # Fixed hold-out. Balance the small validation groups using labels only.
    # Few patients have nonzero JSNL, so some groups are single-grade.
    with h5py.File(h5) as hf:
        grades = np.array([[[hf[p+s]['kl_grade'][0], *hf[p+s]['aux_feature'][0]]
                             for s in ('_L', '_R')] for p in pool])
    def coverage(indices):
        return sum(len(set(col) - {-999}) > 1 for col in grades[indices].reshape(-1, 7).T)
    rng = np.random.default_rng(42)
    candidates = (np.array_split(rng.permutation(len(pool)), 5) for _ in range(2000))
    groups = max(candidates, key=lambda g: sorted(coverage(i) for i in g))
    # Exercise the least diverse validation folds first. Never edit the grade table.
    groups.sort(key=coverage)
    manifest['algorithm'] = 'smoke14_grouped_label_coverage'
    for fold, group in zip(manifest['folds'], groups):
        held = {pool[i] for i in group}
        for part in ('train', 'val'):
            fold[part] = [k for k in manifest['pool_ids'] if (k[:-2] in held) == (part == 'val')]
    manifest['purpose'] = 'smoke14'
    (out/'cv_folds.json').write_text(json.dumps(manifest, indent=2))
    return load_protocol(smoke_dir=out)


def verify(task, protocol, models, results):
    report = json.loads((results/'metrics.json').read_text())
    assert report['protocol_sha256'] == digest(protocol)
    assert len(report['folds']) == len(report['checkpoints']) == 5
    selection = 'kl' if task == 'kl' else 'avg'
    assert report['selection'] == selection
    with h5py.File(h5) as hf:
        for i, checkpoint in enumerate(report['checkpoints'], 1):
            assert checkpoint['file'] == f'best_model_{selection}_kappa_fold{i}.pth'
            history = [json.loads(line) for line in (models/f'history_fold{i}.jsonl').read_text().splitlines()]
            assert len(history) == EPOCHS
            assert all(np.isfinite([r['train_loss'], r['val_loss']]).all() for r in history)
            scores = [np.mean(np.array([m['kappa'] for m in r['val'].values()], dtype=float)) for r in history]
            assert checkpoint['epoch'] == int(np.nanargmax(scores)) + 1
            with np.load(results/f'test_pred_fold{i}.npz') as data:
                assert data['ids'].tolist() == protocol['test_ids']
                names = ['kl'] if task == 'kl' else ['kl','jsnm','jsnl','osfm','ostm','ostl','osfl']
                for j, name in enumerate(names):
                    truth = [hf[k]['kl_grade'][0] if j == 0 else hf[k]['aux_feature'][0,j-1]
                             for k in protocol['test_ids']]
                    np.testing.assert_array_equal(data['true_'+name], truth)
                    assert report['folds'][i-1][name]['n'] == sum(v != -999 for v in truth)
                    probs = data['prob_'+name]
                    assert probs.shape == (6, 5 if j == 0 else 4)
                    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
                    np.testing.assert_array_equal(probs.argmax(1), data['pred_'+name])
    print(task, '5 folds passed', flush=True)


def make_most_fixture():
    # Synthetic MOST layout exercises KL-only scoring and excluded grades.
    fixture = out/'most_fixture.h5'
    rng = np.random.default_rng(42)
    with h5py.File(fixture, 'w') as hf:
        for key in ('subject_ids', 'image_ids', 'patch_point_indices'):
            hf[key] = []
        for i, grade in enumerate([0, 1, 2, 3, 4, -999, 8, 9]):
            hf[f'{i}_L/kl_grade'] = [grade]
            hf[f'{i}_L/patches'] = rng.integers(0, 65536, (41, 16, 16, 1), dtype=np.uint16)


def verify_inference(task, protocol, models, config):
    oai, most = models.parent/'oai', models.parent/'most'
    verify(task, protocol, models, oai)
    reports = [json.loads((folder/'metrics.json').read_text()) for folder in (oai, most)]
    for report, dataset in zip(reports, ('oai', 'most')):
        assert report['task'] == task and report['selection'] == config['selection']
        assert report['labels'] == ('kl' if dataset == 'most' else task)
        assert report['dataset'] == dataset and Path(report['models']) == models
        assert report['training_config'] == {k: config[k] for k in ('git_commit', 'bn_momentum', 'scheduler_loss')}
    assert reports[0]['checkpoints'] == reports[1]['checkpoints']
    assert list(reports[1]['summary']) == ['kl']
    for i in range(1, 6):
        with np.load(most/f'test_pred_fold{i}.npz') as pred:
            assert set(pred.files) == {'ids', 'true_kl', 'pred_kl', 'prob_kl'}
            assert pred['ids'].tolist() == [f'{j}_L' for j in range(5)]
            np.testing.assert_array_equal(pred['true_kl'], np.arange(5))
            np.testing.assert_allclose(pred['prob_kl'].sum(1), 1, atol=1e-6)
            np.testing.assert_array_equal(pred['prob_kl'].argmax(1), pred['pred_kl'])
            assert reports[1]['folds'][i-1]['kl']['n'] == 5


def check_runner(protocol):
    make_most_fixture()
    command = ['bash', 'scripts/methods/ours.sh', 'all']
    env = dict(os.environ, KNEEOA_SMOKE_DIR=str(out), PY=sys.executable, OMP_NUM_THREADS='2')
    env.pop('PYTHONPATH', None)
    with (out/'run.log').open('a') as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=log, check=True)
    retry = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, check=True)
    assert retry.stdout.count('Skipping verified complete run:') == 2
    assert retry.stdout.count('Skipping verified complete inference:') == 4
    for task in ('kl', 'kl_oarsi'):
        models = out/'ours'/task/'train'
        config = json.loads((models/'config.json').read_text())
        assert config['task'] == task
        assert config['selection'] == ('kl' if task == 'kl' else 'avg')
        assert config['bn_momentum'] == .01 and config['scheduler_loss'] == 'legacy' and config['SEED'] == 42
        if (ROOT/'.git').exists():
            assert config['git_commit'] == subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        for i in range(1, 6):
            weights = json.loads((models/f'class_weights_fold{i}.json').read_text())
            assert len(weights) == (1 if task == 'kl' else 7) and all(np.isclose(np.mean(w), 1) for w in weights.values())
            for line in (models/f'history_fold{i}.jsonl').read_text().splitlines():
                row = json.loads(line)
                assert row['lr'] == row['next_lr'] == 1e-4
                assert row['scheduler_value'] == row['val_loss']
                for part in ('train', 'val'):
                    heads = row[part+'_head_losses']
                    assert heads.keys() == weights.keys() and np.isfinite(list(heads.values())).all()
                    assert np.isfinite(row[part+'_weighted_loss'])
                # Each smoke validation set fits in one batch, with all heads active.
                v = row['val_head_losses']
                assert np.isclose(row['val_loss'], sum(v.values()))
                expected = v['kl'] if task == 'kl' else (sum(v.values()) + v['kl']) / 14
                assert np.isclose(row['val_weighted_loss'], expected)
        verify_inference(task, protocol, models, config)
        print(task, 'logs and retry passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=ROOT.parent/'Bilateral_PA_Fixed_Flexion_Knee')
    parser.add_argument('--points', type=Path, default=ROOT.parent/'Points_px')
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    EPOCHS = 5
    (ROOT/'runs').mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix='smoke14-', dir=ROOT/'runs'))
    print('Smoke test only:', out, flush=True)
    h5 = out/'V00_knee_patches_patient_grouped_16_100_all_feature.h5'
    run('preprocessing.prepare_oai', '--images', args.images.resolve(),
        '--points', args.points.resolve(), '--labels', args.labels.resolve(), '--out', out)
    protocol = split()
    check_runner(protocol)
    (out/'PASS.txt').write_text(f'14 patients, 28 knees. Both tasks passed 5 folds x {EPOCHS} epochs, fixed 6-knee test. Smoke test only.\n')
    print('PASS', out/'PASS.txt', flush=True)
