"""Operating parameters for applying the frozen five-fold ensemble to a new cohort.

Fitted once on the pooled out-of-fold development predictions and then reused unchanged:
Youden threshold (predict expansion if p >= t), high-specificity threshold (90th percentile
of non-expansion predictions, predict expansion if p > t) and logistic recalibration
p_cal = sigmoid(intercept + slope * logit(p)).

    python -m hemazoom.deployment --oof results/cv/oof_predictions.csv --out deployment.json
"""
import argparse
import json

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from evaluation.stats import high_specificity_threshold, youden_threshold


def fit_deployment(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all():
        raise ValueError('deployment fitting requires both outcome classes and finite probabilities')
    x = np.column_stack([np.ones(len(p)), logit(np.clip(p, 1e-6, 1 - 1e-6))])

    def objective(beta):
        z = x @ beta
        return float(np.sum(np.logaddexp(0, z) - y * z))

    def gradient(beta):
        return x.T @ (expit(x @ beta) - y)

    fit = minimize(objective, [0., 1.], jac=gradient, method='BFGS', options={'gtol': 1e-7, 'maxiter': 1000})
    grad = float(np.max(np.abs(gradient(fit.x))))
    if not (grad < 1e-5 and np.isfinite(fit.x).all() and fit.x[1] > 0):
        raise RuntimeError('deployment calibration failed: require finite coefficients, gradient < 1e-5 and positive slope')
    intercept, slope = map(float, fit.x)
    return {'youden_threshold': youden_threshold(y, p, tie_atol=1e-12), 'youden_comparison': '>=',
            'high_specificity_threshold': high_specificity_threshold(y, p), 'high_specificity_comparison': '>',
            'calibration_intercept': intercept, 'calibration_slope': slope, 'calibration_fit_converged': True,
            'calibration_gradient_max_abs': grad, 'n': int(len(y)), 'events': int(sum(y))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--oof', required=True, help='CSV with label and p_he (pooled out-of-fold predictions)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    oof = pd.read_csv(args.oof, float_precision='round_trip')
    params = fit_deployment(oof.label.to_numpy(int), oof.p_he.to_numpy(float))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2)
    print(json.dumps(params, indent=2))


if __name__ == '__main__':
    main()
