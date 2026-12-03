"""Statistics used for the HemaZoom evaluation (patient-level, fixed predictions)."""
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_curve


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def rank_auc(y, scores):
    """AUC of each column of scores (Mann-Whitney with mid-ranks)."""
    y = np.asarray(y, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(scores, axis=0, method='average')
    return (ranks[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap_auc_stratified(y, scores, groups, n=2000, seed=20261113, rng=None):
    """Resample patients within each group x outcome cell (groups = outer fold); shared draws for all columns.

    Pass rng to continue one random stream across several calls (volume-stratum analysis).
    """
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float).reshape(len(y), -1)
    groups = np.asarray(groups)
    cells = [np.flatnonzero((groups == g) & (y == c)) for g in sorted(set(groups)) for c in (0, 1)]
    cells = [c for c in cells if len(c)]
    rng = np.random.default_rng(seed) if rng is None else rng
    draws = np.empty((n, scores.shape[1]))
    for b in range(n):
        ix = np.concatenate([rng.choice(c, len(c), replace=True) for c in cells])
        draws[b] = rank_auc(y[ix], scores[ix])
    return draws


def bootstrap_auc_simple(y, scores, n=5000, seed=20261113):
    """Unstratified patient resampling; resamples with a single outcome class are redrawn."""
    y = np.asarray(y, dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('AUC bootstrap is not estimable: both outcome classes are required')
    scores = np.asarray(scores, dtype=float).reshape(len(y), -1)
    rng = np.random.default_rng(seed)
    draws = np.empty((n, scores.shape[1]))
    rejected = 0
    for b in range(n):
        while True:
            ix = rng.integers(0, len(y), len(y))
            if 0 < y[ix].sum() < len(ix):
                break
            rejected += 1
        draws[b] = rank_auc(y[ix], scores[ix])
    return draws, rejected


def percentile_ci(draws):
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return lo, hi


def _midrank(x):
    order = np.argsort(x, kind='mergesort')
    z = np.asarray(x)[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def delong_cov(y, predictions):
    """AUCs and their DeLong covariance; predictions: models x patients."""
    y = np.asarray(y, dtype=int)
    order = np.argsort(-y, kind='mergesort')
    pred = np.asarray(predictions, dtype=float)[:, order]
    m = int(y.sum())
    n = len(y) - m
    k = pred.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for i in range(k):
        tx[i] = _midrank(pred[i, :m])
        ty[i] = _midrank(pred[i, m:])
        tz[i] = _midrank(pred[i])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    return aucs, np.atleast_2d(np.cov(v01) / m + np.cov(v10) / n)


def delong_test(y, a, b):
    """Two-sided paired DeLong test of AUC(a) - AUC(b)."""
    y = np.asarray(y, dtype=int)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('DeLong requires finite scores')
    if set(np.unique(y)) != {0, 1}:
        return dict(delta_auc=np.nan, delong_p=np.nan)
    if min(int(y.sum()), len(y) - int(y.sum())) < 2:
        aucs = rank_auc(y, np.column_stack([a, b]))
        return dict(delta_auc=float(aucs[0] - aucs[1]), delong_p=np.nan)
    aucs, cov = delong_cov(y, np.stack([a, b]))
    delta = float(aucs[0] - aucs[1])
    variance = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    if not np.isfinite(variance) or variance < -1e-12:
        p = np.nan
    else:
        se = math.sqrt(max(0.0, variance))
        p = float(2 * norm.sf(abs(delta) / se)) if se > 0 else float(delta == 0)
    return dict(delta_auc=delta, delong_p=p)


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.empty_like(pvalues)
    running = 0.0
    for rank, index in enumerate(np.argsort(pvalues)):
        if not np.isfinite(pvalues[index]):
            adjusted[index] = np.nan
            continue
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def youden_threshold(y, p, tie_atol=0.0):
    """Highest threshold maximising sensitivity + specificity - 1 (rule: p >= threshold)."""
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    j = tpr - fpr
    finite = np.isfinite(thresholds)
    best = np.max(j[finite])
    return float(np.max(thresholds[finite & (j >= best - tie_atol)]))


def high_specificity_threshold(y, p):
    """90th percentile of predictions in non-events (rule: p > threshold)."""
    negatives = np.asarray(p, dtype=float)[np.asarray(y, dtype=int) == 0]
    return float(np.quantile(negatives, 0.9, method='higher'))


def calibration_fit(y, p):
    """Logistic recalibration logit(P(y=1)) = intercept + slope * logit(p), Newton-Raphson."""
    x = logit(p)
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.array([0.0, 1.0])

    def objective(value):
        z = design @ value
        return float(np.sum(np.logaddexp(0, z) - y * z))

    for _ in range(100):
        probability = sigmoid(design @ beta)
        gradient = design.T @ (probability - y)
        hessian = design.T @ (design * (probability * (1 - probability) + 1e-9)[:, None])
        step = np.linalg.solve(hessian, gradient)
        current, scale = objective(beta), 1.0
        while scale > 1e-8 and objective(beta - scale * step) > current:
            scale *= 0.5
        beta = beta - scale * step
        if np.max(np.abs(scale * step)) < 1e-9:
            break
    if not np.isfinite(beta).all():
        raise RuntimeError('calibration fit failed')
    return float(beta[0]), float(beta[1])


def fit_intercept_shift(y, p):
    """Intercept-only recalibration: p_cal = sigmoid(logit(p) + c)."""
    x = logit(p)
    y = np.asarray(y, dtype=float)
    result = minimize_scalar(lambda c: float(np.sum(np.logaddexp(0, x + c) - y * (x + c))),
                             bounds=(-10, 10), method='bounded', options={'xatol': 1e-10})
    if not result.success:
        raise RuntimeError('intercept calibration failed')
    return float(result.x)


def wilson(events, total, alpha=0.05):
    if total == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - alpha / 2)
    centre = events / total
    denominator = 1 + z * z / total
    mid = (centre + z * z / (2 * total)) / denominator
    half = z * math.sqrt(centre * (1 - centre) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, mid - half), min(1.0, mid + half))


def classification_metrics(y, p, threshold, strict=False):
    """Sensitivity, specificity, PPV, NPV, accuracy with Wilson 95% CIs; threshold may vary per patient."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    t = np.asarray(threshold, dtype=float)
    call = p > t if strict else p >= t
    tp, fp = int(np.sum(call & (y == 1))), int(np.sum(call & (y == 0)))
    fn, tn = int(np.sum(~call & (y == 1))), int(np.sum(~call & (y == 0)))
    out = dict(threshold=float(t.mean()), threshold_min=float(t.min()), threshold_max=float(t.max()),
               tp=tp, fp=fp, fn=fn, tn=tn)
    for name, a, b in [('sensitivity', tp, tp + fn), ('specificity', tn, tn + fp), ('ppv', tp, tp + fp),
                       ('npv', tn, tn + fn), ('accuracy', tp + tn, len(y))]:
        lo, hi = wilson(a, b)
        out.update({name: a / b if b else np.nan, name + '_ci_low': lo, name + '_ci_high': hi})
    return out


def calibration_bins(y, p, bins=10):
    frame = pd.DataFrame(dict(y=np.asarray(y, dtype=int), p=np.asarray(p, dtype=float)))
    frame['bin'] = pd.qcut(frame.p, bins, labels=False, duplicates='drop')
    rows = []
    for number, group in frame.groupby('bin'):
        lo, hi = wilson(int(group.y.sum()), len(group))
        rows.append(dict(bin=int(number), n=len(group), events=int(group.y.sum()), mean_predicted=float(group.p.mean()),
                         observed=float(group.y.mean()), observed_ci_low=lo, observed_ci_high=hi))
    return rows


def dca_thresholds(spec):
    count = int(round((spec['stop'] - spec['start']) / spec['step'])) + 1
    return np.round(spec['start'] + spec['step'] * np.arange(count), 2)


def decision_curve(y, p, thresholds):
    """Net benefit of treating patients with p >= threshold, with the treat-all reference."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rows = []
    for t in thresholds:
        call = p >= t
        odds = t / (1 - t)
        rows.append(dict(threshold=float(t), net_benefit=(np.sum(call & (y == 1)) - np.sum(call & (y == 0)) * odds) / len(y),
                         treat_all=y.mean() - (1 - y.mean()) * odds, treat_none=0.0))
    return rows
