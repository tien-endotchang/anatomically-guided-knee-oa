"""Shared, frozen patient-grouped folds for the OAI comparison."""
import hashlib
import json
from pathlib import Path

from kneeoa.config import SPLIT_DIR as ROOT

# Knee-level landmark QC, preserving the original fold assignments.
PORTABLE_SHA256 = '384f9742f3898f981e771880e697205ff98d41a020f9b8e83c102be2493642ac'
SPLITS_PATH = ROOT / 'splits.json'
FOLDS_PATH = ROOT / 'cv_folds.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_protocol(protocol, reference, *, smoke=False):
    version = 1 if smoke else 2
    if protocol.get('version') != version or protocol.get('split_seed') != 42 or protocol.get('n_folds') != 5:
        raise ValueError(f'Expected version {version}, five folds and fixed split seed 42')
    if protocol['reference_sha256'] != digest(reference):
        raise ValueError('The authoritative split changed; restore the frozen reference')
    if protocol['test_ids'] != reference['test']:
        raise ValueError('The fixed test IDs/order differ from the authoritative split')
    excluded = set(protocol['excluded_ids'])
    if smoke:
        patients = {k[:-2] for k in protocol['pool_ids']}
        held_out = {k[:-2] for k in protocol['test_ids']}
        if (protocol.get('purpose') != 'smoke14' or len(patients) != 11 or len(held_out) != 3
                or len(protocol['pool_ids']) != 22 or len(set(protocol['test_ids'])) != 6
                or len(protocol['test_ids']) != 6):
            raise ValueError('Expected the isolated 14-patient smoke test')
    if (len(excluded) != (0 if smoke else 9)
            or any(excluded.intersection(reference[part]) for part in ('train', 'val', 'test'))):
        raise ValueError('The source exclusion policy changed or removes a test knee')
    pool = protocol['pool_ids']
    expected = set(reference['train']) | set(reference['val'])
    if len(pool) != len(set(pool)) or set(pool) != expected:
        raise ValueError('Fold pool differs from the authoritative non-test cohort')
    rows = protocol['ordered_eligible']
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected | set(protocol['test_ids']):
        raise ValueError('Invalid eligible ID/label manifest')
    if any(grade not in range(5) for _, grade in rows):
        raise ValueError('Invalid KL labels')
    if [k for k in ids if k in expected] != pool:
        raise ValueError('Fold pool order differs from reference HDF5 order')
    test_patients = {k.rsplit('_', 1)[0] for k in protocol['test_ids']}
    seen_val = []
    if len(protocol['folds']) != 5:
        raise ValueError('Exactly five folds are required')
    for number, fold in enumerate(protocol['folds']):
        train, val = fold['train'], fold['val']
        if fold['fold'] != number or not train or not val:
            raise ValueError('Invalid fold index or empty fold')
        if len(train) != len(set(train)) or len(val) != len(set(val)):
            raise ValueError('Duplicate IDs inside a fold')
        if set(train) & set(val) or set(train) | set(val) != expected:
            raise ValueError('Fold is not a complete train/validation partition')
        tp = {k.rsplit('_', 1)[0] for k in train}
        vp = {k.rsplit('_', 1)[0] for k in val}
        if tp & vp or (tp | vp) & test_patients:
            raise ValueError('Patient leakage between train, validation or test')
        seen_val.extend(val)
    if len(seen_val) != len(expected) or set(seen_val) != expected:
        raise ValueError('Every non-test knee must be validated exactly once')
    if not smoke and digest(protocol) != PORTABLE_SHA256:
        raise ValueError('Unexpected OAI protocol digest. Restore the frozen JSON files.')
    return protocol


def load_protocol(path=None, *, smoke_dir=None):
    root = Path(smoke_dir) if smoke_dir else ROOT
    for name in ('splits.json', 'cv_folds.json'):
        if not (root / name).is_file():
            raise FileNotFoundError(f'Missing {root/name}. Run python -m kneeoa.data.generate_cv_folds --restore from src first.')
    protocol = json.loads((root / 'cv_folds.json').read_text())
    reference = json.loads((root / 'splits.json').read_text())
    validate_protocol(protocol, reference, smoke=bool(smoke_dir))
    if path:
        checkpoint = json.loads(Path(path).read_text())
        if digest(checkpoint) != digest(protocol):
            raise ValueError('Checkpoint was trained with different folds')
    return protocol


def validate_reference_rows(protocol, groups, grades):
    rows = [[str(k), g] for k, g in zip(groups, grades, strict=True) if k not in protocol['excluded_ids']]
    if rows != protocol['ordered_eligible']:
        raise ValueError('HDF5 eligibility, KL labels or source order changed; shared folds are stale')


def fold_ids(protocol, fold_number):
    """Use 1–5 as in checkpoint names. JSON indices remain 0–4."""
    if fold_number not in range(1, 6):
        raise ValueError('Expected fold number 1–5')
    fold = protocol['folds'][fold_number - 1]
    return tuple(fold['train']), tuple(fold['val']), tuple(protocol['test_ids'])
