import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def read_index(path):
    """index.csv from preprocess.run; cache paths become absolute."""
    path = Path(path)
    frame = pd.read_csv(path, dtype={'case_id': str}, float_precision='round_trip')
    if frame.case_id.isna().any() or not frame.case_id.is_unique:
        raise ValueError('index case identifiers must be present and unique')
    frame['cache'] = [str((path.parent / c).resolve()) for c in frame.cache]
    return frame


def read_predictions(path, expected):
    frame = pd.read_csv(path, dtype={'case_id': str}, float_precision='round_trip')
    if (frame.case_id.isna().any() or not frame.case_id.is_unique
            or set(frame.case_id) != set(expected.case_id)):
        raise ValueError('prediction cases must match the expected fold exactly, without duplicates')
    frame = frame.set_index('case_id').loc[expected.case_id].reset_index()
    if not np.array_equal(frame.label.to_numpy(), expected.label.to_numpy()):
        raise ValueError('prediction labels do not match the index')
    if not np.isfinite(frame.p_he).all() or not frame.p_he.between(0, 1).all():
        raise ValueError('predictions must be finite probabilities in [0, 1]')
    return frame


class CaseDataset(Dataset):
    def __init__(self, frame, cfg, training=False):
        self.frame = frame.reset_index(drop=True)
        self.training = training
        aug = cfg['train']['augmentation']
        # One flip/affine draw per patient, shared by its three planes and three windows.
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(aug['hflip_p']),
            transforms.RandomAffine(aug['rotate_deg'], translate=tuple(aug['translate']),
                                    interpolation=InterpolationMode.BILINEAR)])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with np.load(row.cache, allow_pickle=False) as cache:
            image = torch.from_numpy(cache['image'].astype(np.float32))
        if self.training:
            image = self.augment(image)
        label = float(row.label) if 'label' in self.frame else -1.0
        return image, label, index


def _worker_seed(_):
    value = torch.initial_seed() % 2**32
    random.seed(value)
    np.random.seed(value)
    torch.set_num_threads(1)


def make_loader(frame, cfg, training=False, seed=0, device=None):
    tc = cfg['train']
    return DataLoader(CaseDataset(frame, cfg, training),
                      batch_size=tc['micro_patients'] if training else tc['eval_patients'],
                      shuffle=training, num_workers=tc['num_workers'],
                      pin_memory=device is not None and torch.device(device).type == 'cuda',
                      worker_init_fn=_worker_seed, generator=torch.Generator().manual_seed(seed))
