"""OAI input checks and patch loading adapted from Joint-KneeOA-Grading (73b06a1)."""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from kneeoa.data.cv_protocol import load_protocol, validate_reference_rows

PATCH_SHAPE = (41, 16, 16, 1)


def check_h5(path, task, *, smoke_dir=None, placement=None):
    """Check the complete reference once, before creating any fold datasets."""
    if task not in ('kl', 'kl_oarsi'):
        raise ValueError(task)
    protocol = load_protocol(smoke_dir=smoke_dir)
    groups, grades = [], []
    with h5py.File(path, 'r') as hf:
        if placement not in (None,'grid41_v1') or hf.attrs.get('patch_experiment') != placement:
            raise ValueError('Unexpected patch experiment for this dataset')
        for pid in hf['patient_ids_order'].asstr()[:]:
            for side in ('_L', '_R'):
                g = pid + side
                if g in protocol['excluded_ids'] or g not in hf:
                    continue
                knee = hf[g]
                grade = knee['kl_grade'][0]
                if grade == -999 or not len(knee['patches']):
                    continue
                if knee['patches'].shape != PATCH_SHAPE:
                    raise ValueError(f'{g}: expected {PATCH_SHAPE}')
                if task == 'kl_oarsi' and ('aux_feature' not in knee or knee['aux_feature'].shape != (1, 6)):
                    raise ValueError(f'{g}: KL+OARSI requires aux_feature (1, 6)')
                groups.append(g)
                grades.append(grade)
    missing = set(dict(protocol['ordered_eligible'])) - set(groups)
    if missing:
        raise ValueError(f'{len(missing)} missing OAI knees, first IDs: {sorted(missing)[:5]}')
    validate_reference_rows(protocol, groups, grades)
    return protocol


class KneeMILDataset(Dataset):
    """Use only IDs returned by check_h5. Pass fold-specific transforms explicitly."""
    def __init__(self, h5_file_path, sample_group_names_list, task, transform=None):
        if task not in ('kl', 'kl_oarsi'):
            raise ValueError(task)
        self.h5_file_path = h5_file_path
        self.sample_group_names = tuple(sample_group_names_list)
        self.task = task
        self.transform = transform
        self.cache = {}

    def load(self, group_name):
        """Read each knee once. Later epochs use memory (about 0.4 GB for all OAI knees)."""
        if group_name not in self.cache:
            with h5py.File(self.h5_file_path, 'r') as hf:
                knee = hf[group_name]
                patches = knee['patches'][:]
                kl_grade = knee['kl_grade'][0]
                aux = torch.tensor(knee['aux_feature'][:], dtype=torch.float) if self.task == 'kl_oarsi' else None
            if patches.shape != PATCH_SHAPE or kl_grade not in range(5):
                raise ValueError(f'Invalid OAI sample: {group_name}')
            patches = np.clip(patches / 65535.0, 0.0, 1.0).transpose(0, 3, 1, 2)
            self.cache[group_name] = (torch.from_numpy(patches).float().contiguous(),
                                      torch.tensor(kl_grade, dtype=torch.long), aux)
        return self.cache[group_name]

    def __getitem__(self, idx):
        group_name = self.sample_group_names[idx]
        patches, kl_grade, aux = self.load(group_name)
        if self.transform:
            patches = self.transform(patches)
        return patches, kl_grade, group_name, aux

    def __len__(self):
        return len(self.sample_group_names)


def mil_collate_fn(batch):
    patches, labels, ids, features = zip(*batch)
    aux = None if all(f is None for f in features) else torch.stack(features)
    return list(patches), torch.stack(labels), list(ids), aux
