"""Inspect the fixed protocol, optionally checking all Ours patch inputs."""
import argparse

from kneeoa.data.cv_protocol import digest, load_protocol


def cli():
    from kneeoa.config import SPLIT_DIR
    from kneeoa.methods.ours.config import DEFAULT_H5_FILE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', default=str(DEFAULT_H5_FILE))
    parser.add_argument('--splits-only', action='store_true')
    parser.add_argument('--task', choices=('kl', 'kl_oarsi'), default='kl_oarsi')
    args = parser.parse_args()
    print('Split directory:', SPLIT_DIR)
    if not args.splits_only:
        print('OAI HDF5:', args.h5)
        from kneeoa.methods.ours.dataset import check_h5
        p = check_h5(args.h5, args.task)
        if args.task == 'kl_oarsi':
            import h5py
            import numpy as np
            from kneeoa.methods.ours.model import HEADS
            with h5py.File(args.h5) as h:
                for split in ('pool_ids', 'test_ids'):
                    grades = np.stack([h[k]['aux_feature'][0] for k in p[split]])
                    if not np.isin(grades, [-999, 0, 1, 2, 3]).all():
                        raise ValueError(f'Unexpected OARSI grade in {split}')
                    counts = (grades != -999).sum(axis=0).tolist()
                    print(split, 'valid OARSI', dict(zip(list(HEADS)[1:], counts)))
                    if not (grades == -999).any():
                        raise ValueError('No missing labels found. Check for previous zero imputation.')
        print(f'Ours {args.task} input check passed')
    else:
        p = load_protocol()
    print('SHA256', digest(p))
    for key in ('pool_ids', 'test_ids'):
        ids = p[key]
        print(key, len(ids), 'knees,', len({k.rsplit("_", 1)[0] for k in ids}), 'patients')
    for f in p['folds']:
        print('fold', f['fold'] + 1, 'train', len(f['train']), 'val', len(f['val']))


if __name__ == '__main__':
    cli()
