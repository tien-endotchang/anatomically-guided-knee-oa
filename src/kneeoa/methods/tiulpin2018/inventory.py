"""Read-only inventory of historical PNGs and OAI landmark files."""
from collections import Counter, defaultdict
import re

import cv2

from .roi import bilateral, orientation


def legacy_pngs(root, dataset, labels):
    if not root.is_dir():
        raise FileNotFoundError(root)
    formats = Counter()
    paths = defaultdict(list)
    issues = defaultdict(list)
    pattern = r'(\d+)_00_([LR])' if dataset == 'oai' else r'(M\d{4})(?:_.*)?_00_([LR])'
    for folder in ['0', '1', '2', '3', '4', 'other']:
        for path in sorted((root/folder).glob('*.png')):
            name = str(path.relative_to(root))
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                issues['unreadable'].append(name)
            else:
                formats[f'{image.shape} {image.dtype}'] += 1
            match = re.fullmatch(pattern, path.stem)
            if not match:
                issues['unrecognized'].append(name)
                continue
            key = '_'.join(match.groups())
            paths[key].append(name)
            if key not in labels:
                issues['outside_cohort'].append(name)
            elif folder != str(labels[key]):
                issues['wrong_folder'].append(name)
    if not formats and not issues:
        raise ValueError('No PNG files found in grade folders')
    issues['missing'] = sorted(labels.keys() - paths.keys())
    issues['duplicate'] = sorted(k for k, v in paths.items() if len(v) > 1)
    return dict(formats=formats, expected=len(labels), counts={k: len(v) for k, v in issues.items()}), issues


def oai_landmarks(points, labels):
    if not points.is_dir():
        raise FileNotFoundError(points)
    subjects = sorted({k.rsplit('_', 1)[0] for k in labels})
    review = {}
    for subject in subjects:
        try:
            status = orientation(bilateral(points/subject))
            if status != 'standard':
                review[subject] = status
        except (OSError, ValueError) as exc:
            review[subject] = 'invalid: ' + str(exc)
    return dict(subjects=len(subjects), flags=Counter(v.split(':')[0] for v in review.values())), review
