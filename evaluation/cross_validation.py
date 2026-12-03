"""Pooled out-of-fold evaluation of the five fold models on the development cohort.

    python -m evaluation.cross_validation --config configs/hemazoom.json --runs runs/hemazoom \
        --index work/prepared/index.csv --folds folds.csv --out results/cv

The Youden and high-specificity thresholds and the intercept recalibration are fitted on
each fold's inner validation predictions and applied to that fold's outer validation
patients. AUC 95% CIs come from a patient bootstrap stratified by outer fold x outcome,
with the same draws for HemaZoom and baseline hematoma volume. The pooled out-of-fold
predictions also give the frozen deployment parameters (deployment.json) that are later
applied unchanged to an external cohort.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluation.stats import (bootstrap_auc_stratified, calibration_bins, calibration_fit, classification_metrics,
                              dca_thresholds, decision_curve, delong_test, fit_intercept_shift,
                              high_specificity_threshold, holm, logit, percentile_ci, sigmoid, youden_threshold)
from hemazoom.config import load_config
from hemazoom.data import read_index, read_predictions
from hemazoom.deployment import fit_deployment
from hemazoom.folds import fold_paths, read_folds


def volume_strata(ec):
    cuts = np.asarray(ec.get('volume_strata_ml', [15, 30]), dtype=float)
    if cuts.shape != (2,) or not np.isfinite(cuts).all() or not 0 < cuts[0] < cuts[1]:
        raise ValueError('volume_strata_ml must contain two increasing positive finite cutpoints')
    a, b = cuts
    return [(f'<{a:g}mL', 0, a), (f'{a:g}-<{b:g}mL', a, b), (f'>={b:g}mL', b, np.inf)]


def read_runs(runs, index, folds):
    outer, thresholds = [], []
    paths = fold_paths(runs, 'outer_predictions.csv')
    if sorted(folds) != list(range(1, 6)):
        raise ValueError('exactly five outer folds are required')
    for path in paths:
        fold = int(path.parent.name[4:])
        inner = read_predictions(path.parent / 'inner_predictions.csv',
                                 index[index.case_id.isin(folds[fold]['inner_val'])])
        y, p = inner.label.to_numpy(int), inner.p_he.to_numpy(float)
        row = dict(fold=fold, inner_n=len(inner), inner_events=int(y.sum()), youden=youden_threshold(y, p),
                   high_specificity=high_specificity_threshold(y, p), intercept_shift=fit_intercept_shift(y, p))
        thresholds.append(row)
        frame = read_predictions(path, index[index.case_id.isin(folds[fold]['outer_val'])])
        frame['fold'] = fold
        for key in ('youden', 'high_specificity', 'intercept_shift'):
            frame[key] = row[key]
        outer.append(frame)
    frame = pd.concat(outer, ignore_index=True)
    if not frame.case_id.is_unique:
        raise ValueError('a case appears in more than one outer fold')
    if set(frame.case_id) != set(index.case_id):
        raise ValueError('outer predictions must cover the complete index exactly once')
    # Bootstrap draws depend on row order; the study used patients sorted by identifier.
    return frame.sort_values('case_id').reset_index(drop=True), pd.DataFrame(thresholds)


def auc_with_ci(y, p, draws):
    lo, hi = percentile_ci(draws)
    return dict(auc=float(roc_auc_score(y, p)), auc_ci_low=float(lo), auc_ci_high=float(hi))


def paired_delta(y, a, b, draws_a, draws_b):
    lo, hi = percentile_ci(draws_a - draws_b)
    return dict(**delong_test(y, a, b), delta_ci_low=float(lo), delta_ci_high=float(hi))


def add_holm(strata, key='hemazoom_vs_volume_delong_p'):
    """Holm adjustment of the HemaZoom-vs-volume DeLong P values across the volume strata."""
    for row, p in zip(strata, holm([row.get(key, np.nan) for row in strata])):
        row[key + '_holm'] = float(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--index', required=True, help='index.csv with volume_ml (baseline hematoma volume)')
    ap.add_argument('--folds', required=True, help='the same folds.csv used for training')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label-column', default='label', help='outcome column in index.csv (default: label)')
    args = ap.parse_args(argv)
    ec = load_config(args.config)['evaluation']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = read_index(args.index)
    if args.label_column != 'label':
        if args.label_column not in index:
            raise ValueError(f'label column {args.label_column} not found in index')
        folds = read_folds(args.folds, index.case_id)
        frame, thresholds = read_runs(args.runs, index, folds)
        frame['label'] = frame.case_id.map(index.set_index('case_id')[args.label_column]).astype(int)
    else:
        folds = read_folds(args.folds, index.case_id)
        frame, thresholds = read_runs(args.runs, index, folds)
    volume = index.set_index('case_id').volume_ml
    frame['volume_ml'] = frame.case_id.map(volume)
    if frame.volume_ml.isna().any():
        raise ValueError('volume_ml missing for some cases')
    y, p, v = frame.label.to_numpy(int), frame.p_he.to_numpy(float), frame.volume_ml.to_numpy(float)
    cv = ec['cv_bootstrap']
    draws = bootstrap_auc_stratified(y, np.column_stack([p, v]), frame.fold, cv['n'], cv['seed'])
    intercept, slope = calibration_fit(y, p)
    metrics = dict(
        n=len(frame), events=int(y.sum()),
        hemazoom=dict(**auc_with_ci(y, p, draws[:, 0]), average_precision=float(average_precision_score(y, p)),
                      brier=float(np.mean((p - y) ** 2)), calibration_intercept=intercept, calibration_slope=slope,
                      youden=classification_metrics(y, p, frame.youden),
                      high_specificity=classification_metrics(y, p, frame.high_specificity, strict=True)),
        volume_ml=auc_with_ci(y, v, draws[:, 1]),
        hemazoom_vs_volume=paired_delta(y, p, v, draws[:, 0], draws[:, 1]),
        fold_auc={int(k): float(roc_auc_score(g.label, g.p_he)) for k, g in frame.groupby('fold')},
        bootstrap=dict(cv, unit='patient'))

    strata, rng = [], np.random.default_rng(ec['volume_strata_bootstrap']['seed'])
    for name, lo, hi in volume_strata(ec):
        z = frame[(frame.volume_ml >= lo) & (frame.volume_ml < hi)]
        yz = z.label.to_numpy(int)
        row = dict(stratum=name, n=len(z), events=int(yz.sum()))
        if 0 < yz.sum() < len(yz):
            scores = z[['p_he', 'volume_ml']].to_numpy(float)
            own = bootstrap_auc_stratified(yz, scores, z.fold, cv['n'], cv['seed'])
            shared = bootstrap_auc_stratified(yz, scores, z.fold, ec['volume_strata_bootstrap']['n'], rng=rng)
            for j, key in enumerate(['hemazoom', 'volume_ml']):
                row.update({f'{key}_{k}': x for k, x in auc_with_ci(yz, scores[:, j], own[:, j]).items()})
            row.update({f'hemazoom_vs_volume_{k}': x for k, x in
                        paired_delta(yz, scores[:, 0], scores[:, 1], shared[:, 0], shared[:, 1]).items()})
            row.update({f'youden_{k}': x for k, x in classification_metrics(yz, z.p_he, z.youden).items()})
            row.update(mean_predicted=float(z.p_he.mean()), observed=float(yz.mean()))
        strata.append(row)
    add_holm(strata)

    calibrated = sigmoid(logit(p) + frame.intercept_shift.to_numpy(float))
    grid = dca_thresholds(ec['dca_thresholds'])
    bins, dca = [], []
    for kind, q in [('raw', p), ('inner_intercept_calibrated', calibrated)]:
        bins += [dict(probability=kind, **b) for b in calibration_bins(y, q)]
        dca += [dict(probability=kind, **d) for d in decision_curve(y, q, grid)]

    deployment = fit_deployment(y, p)
    frame.assign(p_he_inner_calibrated=calibrated).to_csv(out / 'oof_predictions.csv', index=False)
    thresholds.to_csv(out / 'fold_thresholds.csv', index=False)
    pd.DataFrame(strata).to_csv(out / 'volume_strata.csv', index=False)
    pd.DataFrame(bins).to_csv(out / 'calibration_bins.csv', index=False)
    pd.DataFrame(dca).to_csv(out / 'decision_curve.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=float), encoding='utf-8')
    (out / 'deployment.json').write_text(json.dumps(deployment, indent=2), encoding='utf-8')
    h = metrics['hemazoom']
    print(f"OOF AUC {h['auc']:.3f} ({h['auc_ci_low']:.3f}-{h['auc_ci_high']:.3f}); volume AUC "
          f"{metrics['volume_ml']['auc']:.3f}; DeLong P {metrics['hemazoom_vs_volume']['delong_p']:.3g} -> {out}")


if __name__ == '__main__':
    main()
