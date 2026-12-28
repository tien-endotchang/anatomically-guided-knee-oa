"""Build and independently recheck the Tiulpin 2018 ROI cache."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from tempfile import mkdtemp
from pathlib import Path

import cv2
import numpy as np

from kneeoa.data.cv_protocol import digest
from .roi import bilateral, extract, orientation, patch_pair, read_xray
from .sources import cohort, index_sources


def checksum(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def validate(directory, dataset, labels, sample=False):
    summary = json.loads((directory/'summary.json').read_text())
    rows = json.loads((directory/'manifest.json').read_text())
    if (summary['dataset'] != dataset or summary['sample'] != sample
            or summary['manifest_sha256'] != digest(rows) or not rows):
        raise ValueError('Unexpected dataset, scope or manifest checksum')
    if sample:
        labels = {k: labels[k] for k in rows}
    if {k: row['kl'] for k, row in rows.items()} != labels:
        raise ValueError('Unexpected knee IDs or KL grades')
    if {p.stem for p in (directory/'roi').glob('*.png')} != set(labels):
        raise ValueError('ROI files differ from manifest')
    for key, row in rows.items():
        if row['flipped'] != key.endswith('_L'):
            raise ValueError(f'Invalid orientation metadata for {key}')
        roi = cv2.imread(str(directory/'roi'/f'{key}.png'), cv2.IMREAD_UNCHANGED)
        if roi is None or checksum(roi) != row['roi_sha256']:
            raise ValueError(f'Corrupt ROI for {key}')
        pair = patch_pair(roi)
        if checksum(pair) != row['pair_sha256']:
            raise ValueError(f'Patch pair differs for {key}')
    return summary


def ensure_cache(directory, dataset, images, points, labels, records, *, sample=False,
                 allow_build=True):
    """Publish verified inputs only. The study runner holds the job lock."""
    if directory.exists():
        if (directory/'summary.json').is_file() and (directory/'manifest.json').is_file():
            # Recheck even if verified.json exists. Never replace a corrupt complete cache.
            return validate(directory, dataset, labels, sample)
        if (directory/'verified.json').exists() or directory.is_symlink() or not directory.is_dir():
            raise ValueError(f'Unexpected or damaged input cache at {directory}. Inspect privately.')
    if not allow_build:
        raise ValueError(f'Missing or incomplete cache at {directory}. Check preprocessing before reuse.')

    directory.parent.mkdir(parents=True, exist_ok=True)
    # Older runners wrote in place. Keep an interrupted attempt and its failure report.
    if directory.exists():
        backup = Path(mkdtemp(prefix=f'{directory.name}-incomplete-', dir=directory.parent))
        directory.rename(backup/'cache')
        print('Preserved incomplete inputs at', backup/'cache', flush=True)
    attempt = Path(mkdtemp(prefix=f'{directory.name}-build-', dir=directory.parent))
    stage = attempt/'cache'
    try:
        info = prepare(stage, dataset, images, points, labels, records, sample)
        stage.rename(directory)
    except Exception:
        print(f'{dataset} preprocessing failed. Inspect {attempt} and the original error. '
              'Keep any cache/failures.json private.', flush=True)
        raise
    attempt.rmdir()
    return info


def prepare(directory, dataset, images, points, labels, records, sample=False):
    sources = index_sources(images, points, records)
    wanted = defaultdict(list)
    for key in labels:
        subject, side = key.rsplit('_', 1)
        if sample and subject not in sources:
            continue
        wanted[subject].append(side)
    if not wanted:
        raise ValueError('No matching study radiographs')
    directory.mkdir(parents=True, exist_ok=False)
    failures = {}
    checks = {}
    review = {}
    for subject in sorted(wanted):
        candidates = sources.get(subject, [])
        try:
            if len(candidates) != 1:
                raise ValueError(f'Expected one matching source, found {len(candidates)}')
            path, base = candidates[0]
            if not path.is_file():
                raise FileNotFoundError(path)
            sides = bilateral(base)
            checks[subject] = (path, sides)
            status = orientation(sides)
            if status != 'standard':
                review[subject] = status
        except (OSError, ValueError) as exc:
            failures[subject] = str(exc)
    write_json(directory/'review.json', review)
    if failures:
        write_json(directory/'failures.json', failures)
        raise ValueError(f'{len(failures)} source errors. See {directory}/failures.json')
    (directory/'roi').mkdir()
    rows = {}
    for i, (subject, (path, sides)) in enumerate(checks.items(), 1):
        if i == 1 or i % 100 == 0:
            print(f'Processing {i}/{len(checks)} radiographs', flush=True)
        try:
            image, source = read_xray(path)
            for side in wanted[subject]:
                key = f'{subject}_{side}'
                roi, geometry = extract(image, sides[side], source['spacing_mm'], side)
                pair = patch_pair(roi)
                if not cv2.imwrite(str(directory/'roi'/f'{key}.png'), roi):
                    raise OSError('PNG write failed')
                rows[key] = dict(kl=labels[key], source=str(path.relative_to(images)),
                                 landmarks_sha256=checksum(sides[side]), **source, **geometry,
                                 orientation=orientation(sides), roi_sha256=checksum(roi),
                                 pair_sha256=checksum(pair))
        except Exception as exc:
            write_json(directory/'failures.json', {subject: f'{type(exc).__name__}: {exc}'})
            raise
    write_json(directory/'manifest.json', rows)
    info = dict(dataset=dataset, sample=sample, subjects=len(checks), knees=len(rows),
                grades=Counter(row['kl'] for row in rows.values()),
                review_subjects=Counter(review.values()),
                padded_knees=sum(any(row['pad_ltrb']) for row in rows.values()),
                manifest_sha256=digest(rows))
    write_json(directory/'summary.json', info)
    result = validate(directory, dataset, labels, sample)
    write_json(directory/'verified.json', {'manifest_sha256': info['manifest_sha256']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify', 'inventory'])
    parser.add_argument('dataset', choices=['oai', 'most'])
    parser.add_argument('--images', type=Path)
    parser.add_argument('--points', type=Path)
    parser.add_argument('--h5', type=Path, default=os.environ.get('KNEEOA_MOST_H5'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sample', action='store_true', help='OAI local smoke test only')
    args = parser.parse_args()
    if args.sample and (args.dataset != 'oai' or args.action == 'inventory'):
        parser.error('--sample is restricted to OAI')
    if args.action == 'prepare' and not (args.images and args.points):
        parser.error('prepare requires --images and --points')
    labels, records = cohort(args.dataset, args.h5)
    if args.action == 'inventory':
        from .inventory import legacy_pngs, oai_landmarks
        if not args.images and not args.points:
            parser.error('inventory requires --images (legacy PNG root) or --points (OAI)')
        if args.points and args.dataset != 'oai':
            parser.error('Standalone landmark inventory is OAI only')
        info, details = {}, {}
        if args.images:
            info['png'], details['png'] = legacy_pngs(args.images, args.dataset, labels)
        if args.points:
            info['landmarks'], details['landmarks'] = oai_landmarks(args.points, labels)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/'summary.json', info)
        write_json(args.out/'review.json', details)
        print(json.dumps(info, indent=2))
        return
    if args.action == 'prepare':
        info = prepare(args.out, args.dataset, args.images, args.points, labels, records, args.sample)
    else:
        info = validate(args.out, args.dataset, labels, args.sample)
    print(json.dumps(info, indent=2))
    if info['review_subjects']:
        print('Landmark geometry flags recorded in review.json. Frozen cohort and labels retained.')


if __name__ == '__main__':
    os.umask(0o077)
    main()
