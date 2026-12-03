"""Score a cohort with the five fold models (mean of the five fold probabilities).

    python -m hemazoom.predict --config configs/hemazoom.json --index work/external/index.csv \
        --runs runs/hemazoom --out results/external_predictions.csv [--deployment deployment.json]

With --deployment, the frozen development thresholds and recalibration are applied
without refitting: he_youden (p >= t), he_high_specificity (p > t) and p_he_calibrated.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.stats import logit, sigmoid
from hemazoom.config import load_config
from hemazoom.data import read_index
from hemazoom.folds import fold_paths
from hemazoom.model import load_checkpoint
from hemazoom.train import predict


def ensemble_predict(cfg, index, runs, device):
    folds = fold_paths(runs, 'model.pt')
    if index.case_id.isna().any() or not index.case_id.is_unique:
        raise ValueError('index case identifiers must be present and unique')
    cols = ['case_id']
    if 'label' in index and (index.label >= 0).all():
        cols.append('label')
    if 'volume_ml' in index:
        cols.append('volume_ml')
    result = index[cols].copy()
    for path in folds:
        model = load_checkpoint(path, device)
        p = predict(model, index, cfg, device)
        if not p.case_id.equals(index.case_id) or not np.isfinite(p.p_he).all() or not p.p_he.between(0, 1).all():
            raise ValueError('each fold must score every case exactly once with a finite probability')
        result[f'p_{path.parent.name}'] = p.p_he.to_numpy()
        del model
    columns = [f'p_{p.parent.name}' for p in folds]
    result['p_he'] = result[columns].mean(axis=1, skipna=False)
    return result


def apply_deployment(result, params):
    p = result.p_he.to_numpy(float)
    result['he_youden'] = (p >= params['youden_threshold']).astype(int)
    result['he_high_specificity'] = (p > params['high_specificity_threshold']).astype(int)
    result['p_he_calibrated'] = sigmoid(params['calibration_intercept'] + params['calibration_slope'] * logit(p))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--deployment')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    result = ensemble_predict(cfg, read_index(args.index), args.runs, torch.device(args.device))
    if args.deployment:
        result = apply_deployment(result, json.loads(Path(args.deployment).read_text(encoding='utf-8')))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f'scored {len(result)} cases with {sum(c.startswith("p_fold") for c in result)} fold models -> {args.out}')
    if not np.isfinite(result.p_he).all():
        raise RuntimeError('missing fold prediction')


if __name__ == '__main__':
    main()
