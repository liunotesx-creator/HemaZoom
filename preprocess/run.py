"""Prepare HemaZoom inputs for every case in a CSV.

    python -m preprocess.run --config configs/hemazoom.json --cases labels.csv \
        --images data/images --masks data/masks --out work/prepared

The cases CSV needs a case_id column; label (0/1) and stratum are optional and are
copied to the index. CT and mask files are looked up as <dir>/<case_id>.nii.gz (or .nii),
unless the CSV provides image and mask columns with explicit paths.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from hemazoom.config import load_config
from preprocess.hemazoom_input import prepare_case

EXTENSIONS = ('.nii.gz', '.nii')


def find_file(folder, case_id):
    for ext in EXTENSIONS:
        path = Path(folder) / f'{case_id}{ext}'
        if path.exists():
            return path
    raise FileNotFoundError(f'no image for case {case_id} in {folder}')


def _work(task):
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    case_id, image_path, mask_path, cfg, flip, out_path = task
    result = prepare_case(image_path, mask_path, cfg, flip=flip)
    np.savez_compressed(out_path, image=result['image'], lesion=result['lesion'])
    return case_id, result['volume_ml']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--images')
    ap.add_argument('--masks')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument('--mask-outside-hematoma', action='store_true',
                    help='set pixels outside the baseline hematoma mask to 0 (each window lower bound)')
    args = ap.parse_args(argv)
    if args.workers < 0:
        ap.error('--workers must be nonnegative (0 runs serially)')
    cfg = load_config(args.config)['preprocess']
    if args.mask_outside_hematoma:
        cfg['mask_outside_hematoma'] = True
    cases = pd.read_csv(args.cases, dtype={'case_id': str})
    if not cases.case_id.is_unique:
        raise ValueError('case_id values must be unique')
    out = Path(args.out)
    (out / 'arrays').mkdir(parents=True, exist_ok=True)
    flips = {str(c) for c in cfg.get('row_flip_case_ids', [])}
    tasks = []
    for row in cases.itertuples(index=False):
        image = getattr(row, 'image', None) or find_file(args.images, row.case_id)
        mask = getattr(row, 'mask', None) or find_file(args.masks, row.case_id)
        tasks.append((row.case_id, str(image), str(mask), cfg, row.case_id in flips,
                      str(out / 'arrays' / f'{row.case_id}.npz')))
    if args.workers == 0:
        volumes = dict(map(_work, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            volumes = dict(pool.map(_work, tasks))
    index = pd.DataFrame({'case_id': cases.case_id,
                          'label': cases.label.astype(int) if 'label' in cases else -1,
                          'volume_ml': cases.case_id.map(volumes),
                          'cache': [f'arrays/{c}.npz' for c in cases.case_id]})
    if 'stratum' in cases:
        index['stratum'] = cases.stratum.astype(str)
    index.to_csv(out / 'index.csv', index=False)
    print(f'prepared {len(index)} cases -> {out / "index.csv"}')


if __name__ == '__main__':
    main()
