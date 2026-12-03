"""Class activation maps (CAM) of HemaZoom on the outer-fold patients.

    python -m evaluation.cam --config configs/hemazoom.json --index work/prepared/index.csv \
        --folds folds.csv --runs runs/hemazoom --deployment results/cv/deployment.json --out results/cam

Each plane logit is global average pooling of the final 7 x 7 feature map followed by one
linear unit, so CAM(h, w) = w . A[:, h, w] and the plane logit equals mean(CAM) + b
(Zhou et al., CVPR 2016). On the centre plane the 7 x 7 grid (32 px cells, ~13.7 mm in
the 96 mm field) is split into hematoma, margin (within 32 px / <=13.7 mm of the hematoma)
and farther regions using the resized hematoma mask. A mismatch control re-scores each map
against the masks of other patients from the same outer fold and volume stratum.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from hemazoom.config import load_config
from hemazoom.data import make_loader, read_index, read_predictions
from hemazoom.folds import fold_paths, read_folds
from hemazoom.model import load_checkpoint
from hemazoom.train import forward

REGIONS = ['lesion', 'margin', 'far']
GRID = 7


def _volume_bins(ec):
    cuts = ec.get('volume_strata_ml', [15, 30])
    a, b = cuts[0], cuts[1]
    return [0, a, b, np.inf], [f'<{a:g} mL', f'{a:g}-<{b:g} mL', f'>={b:g} mL']


@torch.inference_mode()
def score_fold(model, frame, cfg, device):
    w = model.head.baseline.weight.detach().float().reshape(-1)
    bias = float(model.head.baseline.bias.detach().float().reshape(-1)[0])
    store = {}
    hook = model.encoder.register_forward_hook(lambda m, i, o: store.__setitem__('A', o))
    prob = np.full((len(frame), 3), np.nan)
    cam = np.full((len(frame), 3, GRID, GRID), np.nan, np.float32)
    try:
        for x, _, index in make_loader(frame, cfg, device=device):
            logits = forward(model, x, device, cfg['train']['precision'])
            feats = store.pop('A').float()
            idx = index.numpy()
            prob[idx] = logits.sigmoid().cpu().numpy()
            cam[idx] = torch.einsum('nchw,c->nhw', feats, w).reshape(len(idx), 3, GRID, GRID).cpu().numpy()
    finally:
        hook.remove()
    if not (np.isfinite(prob).all() and np.isfinite(cam).all()):
        raise RuntimeError('non-finite CAM')
    return prob, cam, bias


def load_case(path):
    with np.load(path, allow_pickle=False) as z:
        return z['image'][1, 0].astype(np.float32), z['lesion'].astype(np.float32) > 0.5


def partition(lesion, cell):
    if not lesion.any():
        return None
    margin = (~lesion) & (ndimage.distance_transform_edt(~lesion) <= cell)
    far = ~(lesion | margin)
    frac = lambda m: m.reshape(GRID, cell, GRID, cell).mean((1, 3))
    cells = frac(lesion) > 0
    near = ndimage.binary_dilation(cells, structure=np.ones((3, 3), bool)) & ~cells
    return dict(lesion=frac(lesion), margin=frac(margin), far=frac(far), cells=cells, near=near)


def localise(c, q):
    pos = np.maximum(c, 0)
    total = pos.sum()
    peak = np.unravel_index(int(np.argmax(c)), c.shape)
    out = dict(peak_region='lesion' if q['cells'][peak] else ('margin' if q['near'][peak] else 'far'),
               zero_response=bool(total <= 0))
    for r in REGIONS:
        out['area_' + r] = float(q[r].mean())
        out['contrib_' + r] = float((c * q[r]).sum() / GRID ** 2)
        out['mass_' + r] = float((pos * q[r]).sum() / total) if total > 0 else np.nan
    out['enrich_lesion'] = out['mass_lesion'] / out['area_lesion']
    return out


def boot_mean(x, rng, n):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), n=int(len(x)))


def gap(d, rng, n):
    """HE minus no-HE mean of the region contributions to the centre-plane logit."""
    cols = ['contrib_' + r for r in REGIONS]
    a, b = d.loc[d.label == 1, cols].to_numpy(), d.loc[d.label == 0, cols].to_numpy()
    if not (len(a) and len(b)):
        return {}

    def est(x, y):
        g = x.mean(0) - y.mean(0)
        return np.r_[g, g.sum(), g / g.sum()]

    point = est(a, b)
    boots = np.array([est(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ['gap_' + r for r in REGIONS] + ['gap_total'] + ['share_' + r for r in REGIONS]
    return {k: dict(est=float(p), lo=float(l), hi=float(h)) for k, p, l, h in zip(names, point, lo, hi)}


def describe(d, rng, n):
    ok = d[~d.zero_response]
    res = dict(n=int(len(d)), he=int(d.label.sum()), zero_response=int(d.zero_response.sum()))
    res['peak_share'] = {r: float((d.peak_region == r).mean()) for r in REGIONS}
    res['peak_lesion_mismatch'] = float(d.mm_peak_lesion.mean())
    for r in REGIONS:
        res['mass_' + r] = float(ok['mass_' + r].mean())
        res['mass_' + r + '_mismatch'] = float(ok['mm_mass_' + r].mean())
        res['area_' + r] = float(d['area_' + r].mean())
    res['enrich_lesion_median'] = float(ok.enrich_lesion.median())
    res['real_minus_mismatch_mass_lesion'] = boot_mean(ok.mass_lesion - ok.mm_mass_lesion, rng, n)
    res['real_minus_mismatch_peak_lesion'] = boot_mean((d.peak_region == 'lesion').astype(float) - d.mm_peak_lesion, rng, n)
    return res


def figures(df, centre, picks, vmax, occupancy, margin_mm, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from torch.nn import functional as F
    up = lambda c: F.interpolate(torch.from_numpy(np.maximum(c, 0)).float()[None, None], size=(224, 224),
                                 mode='bilinear', align_corners=False)[0, 0].numpy()
    names = dict(TP='True positive', FN='False negative', FP='False positive', TN='True negative')
    fig, axes = plt.subplots(4, 4, figsize=(10, 11.2))
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    for r, c in enumerate(['TP', 'FN', 'FP', 'TN']):
        for j, i in enumerate([i for cc, i in picks if cc == c]):
            ct, lesion = load_case(df.cache[i])
            a0, a1 = axes[r, 2 * j], axes[r, 2 * j + 1]
            for a in (a0, a1):
                a.imshow(ct, cmap='gray', vmin=0, vmax=1)
            a0.contour(lesion.astype(float), levels=[0.5], colors='yellow', linewidths=0.8)
            h = np.clip(up(centre[i]) / vmax, 0, 1)
            rgba = plt.cm.inferno(h)
            rgba[..., 3] = 0.7 * h
            a1.imshow(rgba)
            a1.contour(lesion.astype(float), levels=[0.5], colors='cyan', linewidths=0.5)
            a0.set_title(f"{'HE' if df.label[i] else 'no HE'}, p = {df.p_he[i]:.2f}, {df.volume_ml[i]:.0f} mL", fontsize=8)
            a1.set_title('positive CAM', fontsize=8)
        axes[r, 0].set_ylabel(names[c], fontsize=10)
    sm = plt.cm.ScalarMappable(cmap='inferno', norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=axes.ravel().tolist(), orientation='horizontal', fraction=0.025, pad=0.02,
                 label='positive CAM, one colour scale for all panels')
    fig.suptitle('HemaZoom class activation maps, cross-validation (centre plane, 96 mm field)\n'
                 'yellow/cyan line = hematoma mask; cases closest to the class median probability', fontsize=10)
    fig.savefig(out / 'fig_representative_cases.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw=dict(width_ratios=[2.4, 1, 1, 1]))
    ax, labels, colours = axes[0], [], ['#c0392b', '#e59866', '#aab7b8']
    ok = df[df.has_centre_mask & ~df.zero_response]
    for k, (grp, sub) in enumerate([('HE', ok[ok.label == 1]), ('no HE', ok[ok.label == 0])]):
        rows = [('own mask', [sub['mass_' + r].mean() for r in REGIONS]),
                ("other patient's mask", [sub['mm_mass_' + r].mean() for r in REGIONS]),
                ('area share', [sub['area_' + r].mean() for r in REGIONS])]
        for j, (name, vals) in enumerate(rows):
            y, left = k * 4 + j, 0.0
            for v, col in zip(vals, colours):
                ax.barh(y, v, left=left, color=col, edgecolor='white')
                left += v
            labels.append((y, f'{grp}: {name}'))
    ax.set_yticks([y for y, _ in labels])
    ax.set_yticklabels([t for _, t in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('share of positive CAM (or of field area)')
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colours],
              ['hematoma', f'margin <= {margin_mm:.1f} mm', 'farther'], fontsize=7, loc='lower right')
    he = np.maximum(centre[df.label.to_numpy() == 1], 0).mean(0)
    ne = np.maximum(centre[df.label.to_numpy() == 0], 0).mean(0)
    top = max(he.max(), ne.max())
    for a, m, t, v in [(axes[1], occupancy, 'mean hematoma occupancy', 1), (axes[2], he, 'mean positive CAM, HE', top),
                       (axes[3], ne, 'mean positive CAM, no HE', top)]:
        im = a.imshow(m, cmap='inferno', vmin=0, vmax=v)
        a.set_title(t, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / 'fig_localisation_summary.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--deployment', required=True, help='deployment.json; its Youden threshold defines TP/FN/FP/TN')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cc = cfg['cam']
    cell, partners, nboot = cc['cell_px'], cc['mismatch_partners'], cc['bootstrap']['n']
    rng = np.random.default_rng(cc['bootstrap']['seed'])
    if cell * GRID != cfg['preprocess']['output_size']:
        raise ValueError('cell_px x 7 must equal the input size')
    pc = cfg['preprocess']
    margin_mm = cell * pc['field_of_view_px'] * pc['in_plane_spacing_mm'] / pc['output_size']
    threshold = float(json.loads(Path(args.deployment).read_text(encoding='utf-8'))['youden_threshold'])
    index = read_index(args.index)
    folds = read_folds(args.folds, index.case_id)
    checkpoints = fold_paths(args.runs, 'model.pt')
    predictions = fold_paths(args.runs, 'outer_predictions.csv')
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cams, probs, checks = [], [], [], []
    for fold in sorted(folds):
        part = index[index.case_id.isin(folds[fold]['outer_val'])].sort_values('case_id').reset_index(drop=True)
        saved = read_predictions(predictions[fold - 1], part)
        model = load_checkpoint(checkpoints[fold - 1], device)
        prob, cam, bias = score_fold(model, part, cfg, device)
        del model
        logit = cam.mean((2, 3)) + bias
        checks.append(dict(fold=fold, n=len(part),
                           max_abs_diff_p_he=float(np.abs(prob.mean(1) - saved.p_he.to_numpy()).max()),
                           max_abs_diff_decomposition=float(np.abs(1 / (1 + np.exp(-logit)) - prob).max())))
        print(json.dumps(checks[-1]), flush=True)
        for k, row in part.iterrows():
            rows.append(dict(case_id=row.case_id, fold=fold, label=int(row.label), volume_ml=float(row.volume_ml),
                             cache=row.cache, p_he=float(saved.p_he.iloc[k]), p_he_rescored=float(prob[k].mean()),
                             p_centre=float(prob[k, 1]),
                             logit_centre=float(logit[k, 1]), bias=bias))
        cams.append(cam)
        probs.append(prob)
    chk = pd.DataFrame(checks)
    chk.to_csv(out / 'decomposition_check.csv', index=False)
    if not (chk.max_abs_diff_p_he <= 0.002).all():
        raise RuntimeError('CAM replay differs from saved out-of-fold probabilities by more than 0.002')
    if (chk.max_abs_diff_decomposition > cc['decomposition_tolerance']).any():
        raise RuntimeError('CAM does not reproduce the plane probabilities')

    df = pd.DataFrame(rows)
    cam, prob = np.concatenate(cams), np.concatenate(probs)
    centre = cam[:, 1]
    bins, strata_labels = _volume_bins(cfg['evaluation'])
    df['stratum'] = pd.cut(df.volume_ml, bins, right=False, labels=strata_labels).astype(str)
    parts = [partition(load_case(p)[1], cell) for p in df.cache]
    df['has_centre_mask'] = [q is not None for q in parts]
    real = [localise(centre[i], q) if q is not None else {} for i, q in enumerate(parts)]
    df = pd.concat([df, pd.DataFrame(real, index=df.index)], axis=1)
    df['zero_response'] = df['zero_response'].astype('boolean').fillna(False).astype(bool)
    groups = {}
    for i in np.flatnonzero(df.has_centre_mask.to_numpy()):
        groups.setdefault((df.fold[i], df.stratum[i]), []).append(i)
    if min(len(g) for g in groups.values()) <= partners:
        print(f'warning: some fold x stratum groups have <= {partners} patients; fewer mismatch partners used')
    mm = {}
    for g in groups.values():
        count = min(partners, len(g) - 1)
        if count < 1:
            continue
        for pos, i in enumerate(g):
            vals = [localise(centre[i], parts[g[(pos + k) % len(g)]]) for k in range(1, count + 1)]
            mm[i] = {**{'mm_mass_' + r: np.nanmean([v['mass_' + r] for v in vals]) for r in REGIONS},
                     'mm_area_lesion': np.mean([v['area_lesion'] for v in vals]),
                     'mm_peak_lesion': np.mean([v['peak_region'] == 'lesion' for v in vals])}
    mm = pd.DataFrame.from_dict(mm, orient='index').reindex(df.index)
    for column in ['mm_mass_' + r for r in REGIONS] + ['mm_area_lesion', 'mm_peak_lesion']:
        df[column] = mm[column] if column in mm else np.nan
    d = df[df.has_centre_mask]

    df['pred_pos'] = df.p_he >= threshold
    df['class'] = np.where(df.label == 1, np.where(df.pred_pos, 'TP', 'FN'), np.where(df.pred_pos, 'FP', 'TN'))
    picks = []
    for c in ['TP', 'FN', 'FP', 'TN']:
        g = df[(df['class'] == c) & df.has_centre_mask]
        order = (g.p_he - g.p_he.median()).abs().sort_values(kind='mergesort')
        picks += [(c, int(i)) for i in order.index[:2]]
    vmax = float(np.percentile(centre[centre > 0], 99))
    occupancy = np.mean([q['lesion'] for q in parts if q is not None], axis=0)
    figures(df, centre, picks, vmax, occupancy, margin_mm, out)

    summary = dict(n=int(len(df)), he=int(df.label.sum()), with_centre_mask=int(df.has_centre_mask.sum()),
                   youden_threshold=threshold, colour_vmax=vmax,
                   max_abs_diff_p_he=float(chk.max_abs_diff_p_he.max()),
                   max_abs_diff_decomposition=float(chk.max_abs_diff_decomposition.max()),
                   groups={'all': describe(d, rng, nboot), 'HE': describe(d[d.label == 1], rng, nboot),
                           'no HE': describe(d[d.label == 0], rng, nboot),
                           **{s: describe(d[d.stratum == s], rng, nboot) for s in strata_labels}},
                   logit_gap_decomposition={'all': gap(d, rng, nboot), **{s: gap(d[d.stratum == s], rng, nboot)
                                                                         for s in strata_labels}},
                   representative_cases=[dict(cls=c, case_id=df.case_id[i], p_he=df.p_he[i], label=int(df.label[i]),
                                              volume_ml=df.volume_ml[i]) for c, i in picks])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    df.drop(columns=['cache']).to_csv(out / 'per_patient_cam_metrics.csv', index=False)
    np.savez_compressed(out / 'cam_all_planes.npz', case_id=df.case_id.to_numpy().astype(str), cam=cam, prob=prob)
    print(f'CAM for {len(df)} patients -> {out}')


if __name__ == '__main__':
    main()
