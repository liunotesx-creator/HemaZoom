"""Write a small synthetic CT + hematoma-mask cohort (NIfTI) for the smoke test.

No real patient data: each volume is an ellipsoidal 'head' (skull ring, brain) with one
or two hyperdense ellipsoids as hematoma, and a random binary label.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk


def make_case(rng, shape=(24, 240, 240), spacing=(0.5, 0.5, 5.0)):
    z, y, x = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing='ij')
    zc, yc, xc = (np.asarray(shape) - 1) / 2
    head = ((x - xc) / 100) ** 2 + ((y - yc) / 115) ** 2 + ((z - zc) / 11) ** 2
    ct = np.full(shape, -1000, np.float32)
    ct[head <= 1] = 1000
    ct[head <= 0.85] = 35
    ct += rng.normal(0, 4, shape).astype(np.float32)
    mask = np.zeros(shape, np.uint8)
    for k in range(1 + int(rng.random() < 0.3)):
        radius_mm = rng.uniform(8, 25) if k == 0 else rng.uniform(3, 6)
        centre = [rng.uniform(8, 15), rng.uniform(70, 170), rng.uniform(70, 170)]
        blob = (((x - centre[2]) * spacing[0] / radius_mm) ** 2 + ((y - centre[1]) * spacing[1] / (0.8 * radius_mm)) ** 2
                + ((z - centre[0]) * spacing[2] / (0.7 * radius_mm)) ** 2) <= 1
        blob &= head <= 0.85
        mask[blob] = 1
        ct[blob] = rng.normal(65, 5, int(blob.sum()))
    return ct, mask


def to_image(array, spacing, direction):
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    image.SetOrigin((-60.0, -60.0, 0.0))
    return image


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    spacing = (0.5, 0.5, 5.0)
    rows = []
    for i in range(args.n):
        case_id = f'case{i:03d}'
        ct, mask = make_case(rng)
        # Every third case is stored in RAS axis order to exercise the LPS reorientation.
        direction = (-1, 0, 0, 0, -1, 0, 0, 0, 1) if i % 3 == 0 else (1, 0, 0, 0, 1, 0, 0, 0, 1)
        if i % 3 == 0:
            ct, mask = ct[:, ::-1, ::-1].copy(), mask[:, ::-1, ::-1].copy()
        sitk.WriteImage(sitk.Cast(to_image(np.rint(ct).astype(np.int16), spacing, direction), sitk.sitkInt16),
                        str(out / 'images' / f'{case_id}.nii.gz'))
        sitk.WriteImage(to_image(mask, spacing, direction), str(out / 'masks' / f'{case_id}.nii.gz'))
        rows.append(dict(case_id=case_id, label=i % 2))
    pd.DataFrame(rows).to_csv(out / 'cases.csv', index=False)
    print(f'wrote {args.n} synthetic cases -> {out}')


if __name__ == '__main__':
    main()
