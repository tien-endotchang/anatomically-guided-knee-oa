"""Canonical study labels. Never publish the per-knee records."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from kneeoa.config import ROOT, RUNS
from kneeoa.data.cv_protocol import digest, load_protocol

HEADS = ('kl', 'jsnm', 'jsnl', 'osfm', 'ostm', 'ostl', 'osfl')
MOST_FIELDS = ('joint_space_medial', 'joint_space_lateral', 'osteophyte_femur_medial',
               'osteophyte_tibia_medial', 'osteophyte_tibia_lateral', 'osteophyte_femur_lateral')


def fingerprint(ids, grades):
    return digest(sorted(zip(map(str, ids), map(int, grades), strict=True)))


def read_cohorts(oai, most):
    import h5py
    protocol = load_protocol()
    labels = dict(protocol['ordered_eligible'])
    with h5py.File(oai, 'r') as h:
        for split in ('pool_ids', 'test_ids'):
            rows = {}
            for key in protocol[split]:
                knee = h[key]
                if knee['kl_grade'][0] != labels[key]:
                    raise ValueError('OAI KL differs from the fixed protocol')
                rows[key] = [labels[key], *knee['aux_feature'][0]]
            yield 'oai_dev' if split == 'pool_ids' else 'oai', rows
    with h5py.File(most, 'r') as h:
        rows = {}
        for key in h:
            if key.endswith(('_L', '_R')):
                knee = h[key]
                kl = knee['kl_grade'][0]
                if kl not in (-999, 8, 9):
                    rows[key] = [kl, *(knee[name][0] for name in MOST_FIELDS)]
        yield 'most', rows


REFERENCE = json.loads((ROOT / 'manifests/cohorts.json').read_text())


def verify(split, head, ids, grades):
    if fingerprint(ids, grades) != REFERENCE[split][head]:
        raise ValueError(f'{split}/{head}: knee IDs or reference labels differ from the frozen cohort')


def participant_count(rows):
    if not rows or any(len(k) < 3 or not k.endswith(('_L', '_R')) for k in rows):
        raise ValueError('Cannot infer participant from knee ID')
    return len({k[:-2] for k in rows})


def distribution(oai, most, *, participants=None):
    for split, rows in read_cohorts(oai, most):
        if participants is not None:
            participants[split] = participant_count(rows)
        for head, grades in zip(HEADS, zip(*rows.values(), strict=True), strict=True):
            verify(split, head, rows, grades)
            counts = Counter(grades)
            classes = 5 if head == 'kl' else 4
            missing = len(rows) - sum(counts[i] for i in range(classes))
            bins = [counts[i] if i < classes else 'NA' for i in range(5)]
            yield [split, len(rows), head, *bins, missing]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Table I from the corrected study HDF5 files')
    parser.add_argument('--oai', type=Path, required=True)
    parser.add_argument('--most', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=RUNS / 'evaluation/table_i.csv')
    parser.add_argument('--paper', type=Path, help='Fresh directory for manuscript CSV, PDF, PNG and LaTeX')
    args = parser.parse_args()
    participants = {}
    rows = list(distribution(args.oai, args.most, participants=participants))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['cohort', 'knees', 'head', '0', '1', '2', '3', '4', 'missing'])
        writer.writerows(rows)
    print(args.out)
    if args.paper:
        from kneeoa.reporting.distribution import save_table
        save_table(rows, args.paper, participants)
        print(args.paper)
