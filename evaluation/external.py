"""Evaluate frozen HemaZoom predictions on an external cohort.

    python -m evaluation.external --config configs/hemazoom.json \
        --predictions results/external_predictions.csv --deployment results/cv/deployment.json \
        --out results/external [--labels external_cases.csv] [--label-column label]

The predictions CSV (from hemazoom.predict) needs p_he and outcome labels (either in the
predictions file or supplied separately via --labels after freezing predictions); volume_ml
enables the comparison with baseline hematoma volume and the volume strata. Thresholds and
recalibration come from deployment.json and are not refitted. AUC and calibration 95% CIs
use an unstratified patient bootstrap; resamples containing a single outcome class are redrawn.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from evaluation.cross_validation import add_holm, volume_strata
from evaluation.stats import (bootstrap_auc_simple, calibration_bins, calibration_fit, classification_metrics,
                              dca_thresholds, decision_curve, delong_test, fit_intercept_shift, logit,
                              percentile_ci, sigmoid)
from hemazoom.config import load_config


def bootstrap_columns(frame, columns, spec):
    y = frame.label.to_numpy(int)
    scores = frame[columns].to_numpy(float)
    draws, rejected = bootstrap_auc_simple(y, scores, spec['n'], spec['seed'])
    rows = {}
    for j, c in enumerate(columns):
        lo, hi = percentile_ci(draws[:, j])
        rows[c] = dict(auc=float(roc_auc_score(y, scores[:, j])), auc_ci_low=float(lo), auc_ci_high=float(hi))
    return rows, draws, rejected


def bootstrap_calibration(y, q, spec):
    """Point estimates and unstratified bootstrap 95% CIs for calibration slope and fixed-slope intercept."""
    _, slope = calibration_fit(y, q)
    intercept = fit_intercept_shift(y, q)
    rng = np.random.default_rng(spec['seed'])
    slopes, intercepts = [], []
    n = len(y)
    for _ in range(spec['n']):
        while True:
            ix = rng.integers(0, n, n)
            if 0 < y[ix].sum() < n:
                break
        try:
            _, s = calibration_fit(y[ix], q[ix])
            c = fit_intercept_shift(y[ix], q[ix])
        except RuntimeError:
            continue
        if np.isfinite(s) and np.isfinite(c):
            slopes.append(s)
            intercepts.append(c)
    s_lo, s_hi = percentile_ci(np.asarray(slopes))
    c_lo, c_hi = percentile_ci(np.asarray(intercepts))
    return dict(
        calibration_intercept=float(intercept),
        calibration_intercept_ci_low=float(c_lo),
        calibration_intercept_ci_high=float(c_hi),
        calibration_slope=float(slope),
        calibration_slope_ci_low=float(s_lo),
        calibration_slope_ci_high=float(s_hi),
    )


def merge_labels(frame, labels_path, label_column):
    if labels_path is None:
        if label_column not in frame:
            raise ValueError(f'outcome column {label_column} not found in predictions; pass --labels')
        if label_column != 'label':
            frame = frame.copy()
            frame['label'] = frame[label_column]
        return frame
    labels = pd.read_csv(labels_path, dtype={'case_id': str}, float_precision='round_trip')
    if label_column not in labels or not labels.case_id.is_unique:
        raise ValueError(f'labels CSV must have unique case_id and column {label_column}')
    if set(frame.case_id) != set(labels.case_id):
        raise ValueError('case_id sets in predictions and labels CSV do not match')
    merged = frame.drop(columns=['label'], errors='ignore').merge(
        labels[['case_id', label_column]].rename(columns={label_column: 'label'}),
        on='case_id', validate='one_to_one')
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--deployment', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--labels', help='optional CSV with case_id and outcome labels to merge after prediction freeze')
    ap.add_argument('--label-column', default='label', help='outcome column name (default: label)')
    args = ap.parse_args(argv)
    ec = load_config(args.config)['evaluation']
    params = json.loads(Path(args.deployment).read_text(encoding='utf-8'))
    frame = pd.read_csv(args.predictions, dtype={'case_id': str}, float_precision='round_trip')
    frame = merge_labels(frame, args.labels, args.label_column)
    frame = frame[frame.label >= 0].reset_index(drop=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y, p = frame.label.to_numpy(int), frame.p_he.to_numpy(float)
    has_volume = 'volume_ml' in frame and frame.volume_ml.notna().all()
    columns = ['p_he', 'volume_ml'] if has_volume else ['p_he']
    spec = ec['external_bootstrap']
    aucs, draws, rejected = bootstrap_columns(frame, columns, spec)
    calibrated = sigmoid(params['calibration_intercept'] + params['calibration_slope'] * logit(p))
    metrics = dict(n=len(frame), events=int(y.sum()), bootstrap=dict(spec, rejected_single_class=rejected),
                   hemazoom=dict(**aucs['p_he'], average_precision=float(average_precision_score(y, p)),
                                 youden=classification_metrics(y, p, params['youden_threshold']),
                                 high_specificity=classification_metrics(y, p, params['high_specificity_threshold'],
                                                                         strict=True)))
    for kind, q in [('raw', p), ('development_calibrated', calibrated)]:
        cal = bootstrap_calibration(y, q, spec)
        metrics['hemazoom'][kind] = dict(mean_predicted=float(q.mean()), observed=float(y.mean()),
                                         brier=float(np.mean((q - y) ** 2)), log_loss=float(log_loss(y, q, labels=[0, 1])),
                                         **cal)
    if has_volume:
        lo, hi = percentile_ci(draws[:, 0] - draws[:, 1])
        metrics['volume_ml'] = aucs['volume_ml']
        metrics['hemazoom_vs_volume'] = dict(**delong_test(y, p, frame.volume_ml.to_numpy(float)),
                                             delta_ci_low=float(lo), delta_ci_high=float(hi))
        strata = []
        for name, low, high in volume_strata(ec):
            z = frame[(frame.volume_ml >= low) & (frame.volume_ml < high)].reset_index(drop=True)
            row = dict(stratum=name, n=len(z), events=int(z.label.sum()))
            if 0 < z.label.sum() < len(z):
                za, zd, _ = bootstrap_columns(z, columns, spec)
                for c in columns:
                    row.update({f'{c}_{k}': x for k, x in za[c].items()})
                lo, hi = percentile_ci(zd[:, 0] - zd[:, 1])
                row.update({f'hemazoom_vs_volume_{k}': x for k, x in
                            delong_test(z.label.to_numpy(int), z.p_he.to_numpy(float), z.volume_ml.to_numpy(float)).items()})
                row.update(hemazoom_vs_volume_delta_ci_low=float(lo), hemazoom_vs_volume_delta_ci_high=float(hi))
                row.update({f'youden_{k}': x for k, x in
                            classification_metrics(z.label, z.p_he, params['youden_threshold']).items()})
            strata.append(row)
        add_holm(strata)
        pd.DataFrame(strata).to_csv(out / 'volume_strata.csv', index=False)
    grid = dca_thresholds(ec['dca_thresholds'])
    bins, dca = [], []
    for kind, q in [('raw', p), ('development_calibrated', calibrated)]:
        bins += [dict(probability=kind, **b) for b in calibration_bins(y, q)]
        dca += [dict(probability=kind, **d) for d in decision_curve(y, q, grid)]
    pd.DataFrame(bins).to_csv(out / 'calibration_bins.csv', index=False)
    pd.DataFrame(dca).to_csv(out / 'decision_curve.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, default=float), encoding='utf-8')
    h = metrics['hemazoom']
    print(f"external AUC {h['auc']:.3f} ({h['auc_ci_low']:.3f}-{h['auc_ci_high']:.3f}), n={len(frame)} -> {out}")


if __name__ == '__main__':
    main()
