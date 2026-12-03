"""Volume-conditional evaluation: equal-volume concordance, stratified tertiles and spline OR.

    python -m evaluation.volume_conditional --config configs/hemazoom.json \
        --predictions results/cv/oof_predictions.csv --out results/volume_conditional \
        --mode development --tertiles [--spline] [--interval-column interval_hours]

Computes:
1. Equal-volume concordance among expansion / non-expansion pairs within |ln(V1) - ln(V2)|
   < 0.10 and < 0.05 (ties = 0.5), with patient-level bootstrap re-pairing.
2. Within-stratum tertile expansion rates (Wilson 95% CIs), Cochran-Armitage trend tests
   (Holm-adjusted across volume strata) and high-vs-low rate ratios (--tertiles).
3. Natural cubic spline logistic regression (4 df on log1p(baseline volume)) estimating the
   OR per 1-SD increase in standardized logit(p_he), optionally adjusted for scan interval
   (--spline; requires statsmodels and patsy, see requirements-analysis.txt).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from evaluation.stats import holm, logit, wilson
from hemazoom.config import load_config


def volume_groups(v, cuts=(15.0, 30.0)):
    return np.searchsorted(cuts, v, side='right')


def stratum_labels(cuts=(15.0, 30.0)):
    a, b = cuts
    return [f'<{a:g}mL', f'{a:g}-<{b:g}mL', f'>={b:g}mL']


def patient_draws(frame, replicates, seed, stratified=False, stratify_col='label'):
    rng = np.random.default_rng(seed)
    if stratified:
        if 'fold' not in frame:
            raise ValueError('stratified bootstrap requires a fold column in predictions')
        groups = list(frame.groupby(['fold', stratify_col], sort=True).indices.values())
    else:
        groups = [np.arange(len(frame))]
    return np.concatenate([rng.choice(g, (replicates, len(g))) for g in groups], axis=1)


def bincount_draws(draws, n):
    return np.stack([np.bincount(row[row >= 0], minlength=n) for row in draws]).astype(np.int16)


def interval_quantile(draws):
    draws = np.asarray(draws, dtype=float)
    valid = draws[np.isfinite(draws)]
    if not valid.size:
        return dict(ci_low=None, ci_high=None, bootstrap_valid=0, bootstrap_total=len(draws))
    lo, hi = np.quantile(valid, [0.025, 0.975]).tolist()
    return dict(ci_low=float(lo), ci_high=float(hi), bootstrap_valid=len(valid), bootstrap_total=len(draws))


def equal_volume_concordance(frame, names, contrasts, draws, thresholds=(0.10, 0.05),
                             cuts=(15.0, 30.0), label_col='label', population='cohort'):
    y = frame[label_col].to_numpy(int)
    v = frame['volume_ml'].to_numpy(float)
    values = frame[names].to_numpy(float)
    groups = volume_groups(v, cuts)
    group_names = stratum_labels(cuts)
    logv = np.log(v)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    distance = np.abs(logv[pos, None] - logv[None, neg])
    weights = bincount_draws(draws, len(frame))

    definitions = [('all', 'all', None)] + [('positive_stratum', name, g) for g, name in enumerate(group_names)]
    out = []
    for threshold in thresholds:
        for mode, name, g in definitions:
            take = distance < threshold
            if g is not None:
                take &= (groups[pos] == g)[:, None]
            pp, nn = np.where(take)
            if not len(pp):
                continue
            pp, nn = pos[pp], neg[nn]
            win = (values[pp] > values[nn]).astype(float) + 0.5 * (values[pp] == values[nn])
            estimates = win.mean(axis=0)
            boot = []
            for start in range(0, len(weights), 128):
                w = weights[start:start + 128]
                pair_counts = (w[:, pp] * w[:, nn]).astype(np.float64)
                with np.errstate(divide='ignore', invalid='ignore'):
                    boot.append((pair_counts @ win) / pair_counts.sum(axis=1)[:, None])
            boot = np.concatenate(boot)
            base = dict(population=population, threshold=float(threshold), mode=mode, group=name,
                        pairs=int(len(pp)), n=int(len(frame)), events=int(y.sum()))
            matrix = [(m, None, i, None) for i, m in enumerate(names)]
            matrix += [(a, b, names.index(a), names.index(b)) for a, b in contrasts]
            for a, b, i, j in matrix:
                point = estimates[i] if b is None else estimates[i] - estimates[j]
                dist = boot[:, i] if b is None else boot[:, i] - boot[:, j]
                out.append(dict(**base, model=a, reference=b, estimate=float(point), **interval_quantile(dist)))
    return out


def volume_tertile_gradient(frame, draws, score_col='p_he', label_col='label', cuts=(15.0, 30.0), tertiles=3):
    rows, trends = [], []
    groups = volume_groups(frame['volume_ml'].to_numpy(float), cuts)
    group_names = stratum_labels(cuts)
    y = frame[label_col].to_numpy(int)

    for g, group in enumerate(group_names):
        sub = frame.loc[groups == g]
        if len(sub) < tertiles:
            continue
        quant = pd.qcut(sub[score_col], tertiles, labels=False, duplicates='drop')
        if quant.nunique() < tertiles:
            continue
        mapped = np.full(len(frame), -1, dtype=int)
        mapped[sub.index] = np.asarray(quant, dtype=int)
        counts, events = [], []
        level_names = ['low', 'middle', 'high'] if tertiles == 3 else [f'q{j + 1}' for j in range(tertiles)]
        for j, level in enumerate(level_names):
            mask = mapped == j
            n, he = int(mask.sum()), int(y[mask].sum())
            counts.append(n)
            events.append(he)
            lo, hi = wilson(he, n)
            rows.append(dict(stratum=group, score_group=level, n=n, events=he,
                             rate=he / n if n else np.nan, wilson_ci_low=float(lo), wilson_ci_high=float(hi),
                             median_volume_ml=float(frame.loc[mask, 'volume_ml'].median()) if n else np.nan))
        n_total, total_he = sum(counts), sum(events)
        ranks = np.arange(tertiles)
        prop = total_he / n_total
        centered = ranks - np.average(ranks, weights=counts)
        denom = np.sqrt(prop * (1 - prop) * (np.asarray(counts) @ (centered ** 2)))
        ca_z = float((centered @ events) / denom) if denom > 0 else np.nan
        trend_p = float(2 * norm.sf(abs(ca_z))) if np.isfinite(ca_z) else np.nan

        sample_codes, ys = mapped[draws], y[draws]
        low_mask, high_mask = sample_codes == 0, sample_codes == (tertiles - 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_draws = ((high_mask * ys).sum(axis=1) / high_mask.sum(axis=1)) / (
                (low_mask * ys).sum(axis=1) / low_mask.sum(axis=1))
        valid = ratio_draws[~np.isnan(ratio_draws)]
        below, above = np.quantile(valid, [0.025, 0.975], method='inverted_cdf') if valid.size else (np.nan, np.nan)
        point_ratio = (events[-1] / counts[-1]) / (events[0] / counts[0]) if events[0] > 0 else np.inf
        trends.append(dict(stratum=group, high_low_rate_ratio=float(point_ratio) if np.isfinite(point_ratio) else None,
                           ci_low=float(below) if np.isfinite(below) else None,
                           ci_high=float(above) if np.isfinite(above) else None,
                           ca_z=ca_z, trend_p_raw=trend_p))

    if trends:
        for r, adj in zip(trends, holm([t['trend_p_raw'] for t in trends])):
            r['trend_p_holm'] = float(adj)
    return rows, trends


def spline_volume_adjusted_or(frame, score_col='p_he', label_col='label', interval_col=None):
    try:
        import patsy
        import statsmodels.api as sm
    except ImportError as exc:
        raise ImportError('spline regression requires statsmodels and patsy (see requirements-analysis.txt)') from exc

    keep = frame['volume_ml'].notna() & frame[score_col].notna() & frame[label_col].notna()
    if interval_col:
        keep &= frame[interval_col].notna() & (frame[interval_col] > 0)
    sub = frame[keep].reset_index(drop=True)
    y = sub[label_col].to_numpy(int)
    v = sub['volume_ml'].to_numpy(float)
    x_log = np.log1p(v)
    knots = np.quantile(x_log, [0.25, 0.50, 0.75]).tolist()
    lower, upper = float(x_log.min()), float(x_log.max())
    formula = f"1 + cr(x, knots={knots!r}, lower_bound={lower!r}, upper_bound={upper!r}, constraints='center')"
    tr = np.asarray(patsy.dmatrix(formula, {'x': x_log}, return_type='dataframe'))
    mean, scale = tr[:, 1:].mean(axis=0), tr[:, 1:].std(axis=0, ddof=0)
    x_spline = np.column_stack([np.ones(len(v)), (tr[:, 1:] - mean) / scale])

    score = logit(np.clip(sub[score_col].to_numpy(float), 1e-6, 1 - 1e-6))
    standardized = (score - score.mean()) / score.std(ddof=1)

    specs = [('none', None)]
    if interval_col:
        specs += [('linear_hours', sub[interval_col].to_numpy(float)),
                  ('log_hours', np.log(sub[interval_col].to_numpy(float)))]

    out = []
    for mode, adj in specs:
        base = x_spline if adj is None else np.column_stack([x_spline, adj])
        f0 = sm.GLM(y, base, family=sm.families.Binomial()).fit(maxiter=200, tol=1e-12)
        f1 = sm.GLM(y, np.column_stack([base, standardized]), family=sm.families.Binomial()).fit(maxiter=200, tol=1e-12)
        lr = float(2 * (f1.llf - f0.llf))
        ci = np.exp(f1.conf_int()[-1])
        out.append(dict(interval_adjustment=mode, n=int(len(sub)), events=int(y.sum()),
                        or_per_1sd=float(np.exp(f1.params[-1])), or_ci_low=float(ci[0]), or_ci_high=float(ci[1]),
                        lr_chi2=lr, lr_p_raw=float(chi2.sf(lr, 1))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--predictions', required=True, help='CSV with case_id, p_he, volume_ml, label (and fold if stratified)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['development', 'external'], default='development')
    ap.add_argument('--score-column', default='p_he')
    ap.add_argument('--label-column', default='label')
    ap.add_argument('--stratify-label-column', help='outcome column for stratified bootstrap (defaults to --label-column)')
    ap.add_argument('--comparators', nargs='*', default=[], help='extra comparator score columns for equal-volume contrasts')
    ap.add_argument('--tertiles', action='store_true', help='compute within-stratum tertile expansion rates and trend tests')
    ap.add_argument('--spline', action='store_true', help='compute natural cubic spline volume-adjusted OR')
    ap.add_argument('--interval-column', help='scan-interval column in hours for spline sensitivity models')
    args = ap.parse_args(argv)

    cfg = load_config(args.config)['evaluation']
    vc = cfg['volume_conditional']
    cuts = tuple(cfg.get('volume_strata_ml', [15, 30]))
    frame = pd.read_csv(args.predictions, dtype={'case_id': str}, float_precision='round_trip')
    if 'case_id' in frame:
        frame = frame.sort_values('case_id').reset_index(drop=True)
    strat_col = args.stratify_label_column or args.label_column
    stratified = args.mode == 'development' and 'fold' in frame
    boot_cfg = vc['cv_bootstrap'] if args.mode == 'development' else vc['external_bootstrap']
    draws = patient_draws(frame, boot_cfg['n'], boot_cfg['seed'], stratified=stratified, stratify_col=strat_col)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [args.score_column, 'volume_ml'] + list(args.comparators)
    contrasts = [(args.score_column, 'volume_ml')] + [(args.score_column, c) for c in args.comparators]
    eq = equal_volume_concordance(frame, names, contrasts, draws,
                                  thresholds=tuple(vc['log_volume_thresholds']),
                                  cuts=cuts, label_col=args.label_column, population=args.mode)
    pd.DataFrame(eq).to_csv(out / 'equal_volume_concordance.csv', index=False)

    if args.tertiles:
        rows, trends = volume_tertile_gradient(frame, draws, score_col=args.score_column,
                                               label_col=args.label_column, cuts=cuts, tertiles=vc['tertiles'])
        pd.DataFrame(rows).to_csv(out / 'tertile_rates.csv', index=False)
        pd.DataFrame(trends).to_csv(out / 'tertile_trends.csv', index=False)

    if args.spline:
        sp = spline_volume_adjusted_or(frame, score_col=args.score_column, label_col=args.label_column,
                                       interval_col=args.interval_column)
        pd.DataFrame(sp).to_csv(out / 'spline_or.csv', index=False)

    print(f'volume-conditional evaluation ({len(eq)} concordance rows) -> {out}')


if __name__ == '__main__':
    main()
