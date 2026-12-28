"""Restore or verify the frozen knee-level QC split without reassigning folds."""
import csv
import argparse
import json
from pathlib import Path

from kneeoa.config import ROOT
from .cv_protocol import FOLDS_PATH, SPLITS_PATH, digest, load_protocol, validate_protocol

INDEX = ROOT / 'manifests/oai/split_index.csv'


def restore_protocol(h5_path):
    """Expand row assignments using the local HDF5. No new split is sampled."""
    if SPLITS_PATH.exists() and FOLDS_PATH.exists():
        return load_protocol()
    reference, protocol = replay_index(h5_path)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pair = ((SPLITS_PATH, reference), (FOLDS_PATH, protocol))
    for path, data in pair:
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError(f'Conflicting file: {path}. Use a fresh KNEEOA_SPLIT_DIR.')
    for path, data in pair:
        if not path.exists():
            with path.open('x') as stream:
                json.dump(data, stream)
    return load_protocol()


def replay_index(h5_path):
    import h5py

    with INDEX.open(newline='') as stream:
        assignments = list(csv.DictReader(stream))
    with h5py.File(h5_path, 'r') as hf:
        rows = []
        for pid in hf['patient_ids_order'].asstr()[:]:
            for side in ('_L', '_R'):
                key = pid + side
                if key in hf:
                    grade = int(hf[key]['kl_grade'][0])
                    if grade != -999 and len(hf[key]['patches']):
                        rows.append([key, grade])
    return expand_index(rows, assignments)


def expand_index(rows, assignments):
    if len(rows) != len(assignments):
        raise ValueError(f'Expected {len(assignments)} OAI knees before exclusion, got {len(rows)}')
    reference = {'train': [], 'val': [], 'test': []}
    eligible, excluded, membership = [], [], {}
    for (key, grade), entry in zip(rows, assignments, strict=True):
        fold = entry['validation_fold']
        if fold == 'exclude':
            excluded.append(key)
            continue
        reference[entry['original_split']].append(key)
        eligible.append([key, grade])
        if fold != 'test':
            membership[key] = int(fold)
    folds = [dict(fold=i-1, train=[k for k, n in membership.items() if n != i],
                  val=[k for k, n in membership.items() if n == i]) for i in range(1, 6)]
    # Version of the algorithm that produced the published assignments.
    protocol = dict(version=2, n_folds=5, split_seed=42, algorithm='StratifiedGroupKFold+landmarkQC',
                    sklearn_version='1.9.0', reference_sha256=digest(reference),
                    excluded_ids=excluded, ordered_eligible=eligible, pool_ids=list(membership),
                    test_ids=reference['test'], folds=folds)
    validate_protocol(protocol, reference)
    return reference, protocol


def generate_protocol(h5_path, reference_path=None, *, excluded_ids=None):
    """Replay the fixed index for study data. Only synthetic smoke splits are refitted."""
    if reference_path is None and excluded_ids is None:
        return replay_index(h5_path)[1]
    if reference_path is None or excluded_ids != []:
        raise ValueError('Custom split generation is restricted to the isolated smoke test')
    import h5py
    import numpy as np
    import sklearn
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    reference_path = Path(reference_path)
    reference = json.loads(reference_path.read_text())
    rows = []
    with h5py.File(h5_path, 'r') as handle:
        for value in handle['patient_ids_order'][:]:
            patient = value.decode() if isinstance(value, bytes) else str(value)
            for side in ('_L', '_R'):
                knee = patient + side
                if (knee in handle and knee not in excluded_ids
                        and handle[knee]['kl_grade'][0] != -999
                        and handle[knee]['patches'].shape[0] > 0):
                    rows.append([knee, int(handle[knee]['kl_grade'][0])])
    wanted = (set(reference['train']) | set(reference['val'])) - set(excluded_ids)
    pool = [k for k, _ in rows if k in wanted]
    labels = dict(rows)
    grades = np.array([labels[k] for k in pool])
    patients = np.array([k.rsplit('_', 1)[0] for k in pool])
    if len(wanted) != len(pool):
        raise ValueError('Some authoritative non-test knees have no eligible HDF5 input')
    if np.unique(grades, return_counts=True)[1].min() >= 5:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    else:
        splitter = GroupKFold(n_splits=5)
    folds = [dict(fold=i, train=[pool[j] for j in train], val=[pool[j] for j in val])
             for i, (train, val) in enumerate(splitter.split(np.array(pool), grades, groups=patients))]
    protocol = dict(version=1, n_folds=5, split_seed=42,
                    algorithm=type(splitter).__name__, sklearn_version=sklearn.__version__,
                    reference=str(reference_path.resolve()), reference_sha256=digest(reference),
                    source_h5=str(Path(h5_path).resolve()), excluded_ids=list(excluded_ids),
                    ordered_eligible=rows, pool_ids=pool, test_ids=reference['test'], folds=folds)
    return protocol


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    from kneeoa.methods.ours.config import DEFAULT_H5_FILE
    parser.add_argument('--h5', default=DEFAULT_H5_FILE)
    parser.add_argument('--restore', action='store_true', help='Build local split files from the shared index')
    args = parser.parse_args()
    if args.restore:
        restore_protocol(args.h5)
        print('Verified frozen OAI split in', SPLITS_PATH.parent)
        raise SystemExit(0)
    frozen = load_protocol()
    replay = generate_protocol(args.h5)
    differences = [k for k in frozen if frozen[k] != replay[k]]
    if differences:
        raise ValueError(f'Replay differs from frozen protocol: {differences}')
    print('All five partitions, knee order and KL labels match the frozen protocol.')
