"""Rebuild OARSI grades from V00 labels and replace them in an OAI patch file.

Only aux_feature changes. The file is updated in place by default. All work
happens on a temporary copy, which replaces the original after the checks pass,
so an interrupted run leaves the original intact.
"""
import argparse
import sys
import contextlib
import os
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from kneeoa.methods.ours.dataset import check_h5
from kneeoa.methods.ours.preprocessing import prepare_oai as oai


def main(source, labels, out=None):
    source = source.resolve(strict=True)  # Replace the file itself, not a link to it.
    protocol = check_h5(source, 'kl')
    table = np.loadtxt(labels, dtype=str, delimiter='|', ndmin=2)
    fields = [oai.KL_GRADE_COLUMN, oai.JSNM_COLUMN, oai.JSNL_COLUMN, oai.OSFM_COLUMN,
              oai.OSTM_COLUMN, oai.OSTL_COLUMN, oai.OSFL_COLUMN]
    if not set(fields).issubset(np.char.upper(table[0])):
        raise ValueError('Missing V00 grade columns')
    # Preserve original row order and READPRJ priority within each subject.
    groups = {}
    for i, row in enumerate(table[1:], 1):
        groups.setdefault(row[0], [0]).append(i)
    grades = {}
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        for pid in sorted({k[:-2] for k, _ in protocol['ordered_eligible']}):
            rows = table[groups[pid]]
            pairs = [oai.get_values_by_id(rows, pid, f) for f in fields]
            for side, values in zip(('R', 'L'), zip(*pairs)):
                grades[pid + '_' + side] = values
    for key, kl in protocol['ordered_eligible']:
        if grades[key][0] != kl:
            raise ValueError(f'{key}: KL differs from the fixed protocol')
        if not set(grades[key][1:]).issubset({-999, 0, 1, 2, 3}):
            raise ValueError(f'{key}: invalid OARSI grade')
    for part in ('pool_ids', 'test_ids'):
        arr = np.array([grades[k] for k in protocol[part]])
        print(part, 'valid', dict(zip(fields, (arr != -999).sum(0).tolist())))
    if out and out.exists():
        raise FileExistsError(out)
    target = out or source
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        work = Path(tmp.name)
    try:
        shutil.copy2(source, work)
        changed = write_grades(work, protocol, grades)
        check_h5(work, 'kl_oarsi')
        if changed or out:
            os.replace(work, target)
            print('Saved', target)
        else:
            print('Labels were already correct. File left unchanged.')
    finally:
        work.unlink(missing_ok=True)


def write_grades(path, protocol, grades):
    with h5py.File(path, 'r+') as h:
        changed = added = 0
        for key, _ in protocol['ordered_eligible']:
            knee = h[key]
            values = np.array([grades[key][1:]], dtype=np.int32)
            if 'aux_feature' in knee:
                if np.array_equal(knee['aux_feature'][:], values):
                    continue
                changed += 1
                del knee['aux_feature']
            else:
                added += 1
            knee.create_dataset('aux_feature', data=values)
        print(f'OARSI labels added for {added} knees, corrected for {changed} knees')
    return added + changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='Write a new file instead of updating --h5')
    args = parser.parse_args()
    main(args.h5, args.labels, args.out)
