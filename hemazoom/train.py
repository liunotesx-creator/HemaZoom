"""Train HemaZoom on one or all folds of the five-fold cross-validation (with an inner validation split).

    python -m hemazoom.train --config configs/hemazoom.json --index work/prepared/index.csv \
        --folds folds.csv --out runs/hemazoom [--fold 1] [--device cuda]

Per fold k: fit on inner_train for a fixed number of epochs, keep an exponential
moving average (EMA) of the weights, and select the EMA weights of the epoch with the
lowest inner_val cross-entropy. Writes runs/.../fold{k}/model.pt, inner_predictions.csv,
outer_predictions.csv and history.json.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from hemazoom.config import load_config
from hemazoom.data import make_loader, read_index
from hemazoom.folds import read_folds
from hemazoom.model import HemaZoom, load_checkpoint


def seed_everything(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def forward(model, images, device, precision):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
        return model(images.to(device, non_blocking=True))


def loss_vector(logits, y, smoothing):
    """Label-smoothed BCE per plane, averaged over the three planes of each patient."""
    targets = (y * (1 - smoothing) + .5 * smoothing)[:, None].expand_as(logits)
    return F.binary_cross_entropy_with_logits(logits, targets, reduction='none').mean(1)


@torch.inference_mode()
def predict(model, frame, cfg, device):
    model.eval()
    scores = np.full((len(frame), 3), np.nan)
    for x, _, index in make_loader(frame, cfg, device=device):
        scores[index.numpy()] = forward(model, x, device, cfg['train']['precision']).sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise RuntimeError('non-finite prediction')
    result = frame[['case_id', 'label']].copy() if 'label' in frame else frame[['case_id']].copy()
    result['p_he'] = scores.mean(1)
    for k, name in enumerate(['superior', 'center', 'inferior']):
        result['p_' + name] = scores[:, k]
    return result


def cross_entropy(prediction):
    y = prediction.label.to_numpy(int)
    q = np.clip(prediction.p_he.to_numpy(float), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(q) + (1 - y) * np.log1p(-q)).mean())


def fit_fold(cfg, index, split, fold, out_dir, device):
    tc = cfg['train']
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {name: index[index.case_id.isin(split[name])].sort_values('case_id').reset_index(drop=True)
             for name in ('inner_train', 'inner_val', 'outer_val')}
    training, validation = parts['inner_train'], parts['inner_val']
    if (training.label < 0).any() or (validation.label < 0).any():
        raise ValueError('training and inner validation cases need labels')
    stage_seed = tc['seed'] + fold * tc['fold_seed_stride']
    seed_everything(stage_seed)
    model = HemaZoom(cfg['model']['pretrained']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(tc['ema_decay']), use_buffers=True)
    ema.requires_grad_(False)
    ema.eval()
    accumulation = tc['effective_patients'] // tc['micro_patients']
    if accumulation * tc['micro_patients'] != tc['effective_patients']:
        raise ValueError('effective_patients must be a multiple of micro_patients')
    start, floor = tc['warmup_start_factor'], tc['cosine_floor']
    best, history = math.inf, []
    for epoch in range(tc['max_epochs']):
        epoch_seed = stage_seed + epoch * tc['epoch_seed_stride']
        seed_everything(epoch_seed)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = make_loader(training, cfg, True, epoch_seed, device)
        steps = math.ceil(len(batches) / accumulation)
        base_lr = tc['lr'] * (floor + (1 - floor) * (1 + math.cos(math.pi * epoch / tc['max_epochs'])) / 2)
        total = 0.
        for batch, (x, y, _) in enumerate(batches):
            step = batch // accumulation
            # The last optimizer step may cover fewer than effective_patients patients.
            denominator = min(tc['effective_patients'], len(training) - step * tc['effective_patients'])
            warm = start + (1 - start) * step / max(1, steps - 1) if epoch == 0 else 1.
            for group in optimizer.param_groups:
                group['lr'] = base_lr * warm
            losses = loss_vector(forward(model, x, device, tc['precision']),
                                 y.float().to(device, non_blocking=True), tc['label_smoothing'])
            if not torch.isfinite(losses).all():
                raise RuntimeError('non-finite loss')
            (losses.sum() / denominator).backward()
            total += float(losses.detach().sum())
            if (batch + 1) % accumulation == 0 or batch + 1 == len(batches):
                nn.utils.clip_grad_norm_(model.parameters(), tc['grad_clip'], error_if_nonfinite=True)
                optimizer.step()
                ema.update_parameters(model)
                optimizer.zero_grad(set_to_none=True)
        inner = predict(ema.module, validation, cfg, device)
        inner_loss = cross_entropy(inner)
        history.append(dict(epoch=epoch + 1, train_loss=total / len(training), inner_val_bce_ema=inner_loss,
                            lr=optimizer.param_groups[0]['lr']))
        print(json.dumps(dict(fold=fold, **history[-1])), flush=True)
        if inner_loss < best:
            best = inner_loss
            torch.save({'model': ema.module.state_dict(), 'config': cfg, 'fold': fold, 'epoch': epoch + 1},
                       out_dir / 'model.pt')
            inner.to_csv(out_dir / 'inner_predictions.csv', index=False)
    selected = load_checkpoint(out_dir / 'model.pt', device)
    outer = predict(selected, parts['outer_val'], cfg, device)
    outer['fold'] = fold
    outer.to_csv(out_dir / 'outer_predictions.csv', index=False)
    epoch = torch.load(out_dir / 'model.pt', map_location='cpu', weights_only=True)['epoch']
    (out_dir / 'history.json').write_text(json.dumps(dict(selected_epoch=epoch, epochs=history), indent=2))
    return outer


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--folds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fold', default='all', help="fold number or 'all'")
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='config overrides, e.g. train.max_epochs=2')
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    torch.set_num_threads(4)
    index = read_index(args.index)
    folds = read_folds(args.folds, index.case_id)
    chosen = sorted(folds) if args.fold == 'all' else [int(args.fold)]
    device = torch.device(args.device)
    for fold in chosen:
        fit_fold(cfg, index, folds[fold], fold, Path(args.out) / f'fold{fold}', device)


if __name__ == '__main__':
    main()
