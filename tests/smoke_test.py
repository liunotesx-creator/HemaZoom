"""End-to-end smoke test on synthetic data (CPU is enough).

    python -m tests.smoke_test --work work/smoke [--epochs 1] [--workers 0] [--pretrained imagenet|<path>|null]

Runs: synthetic data -> preprocessing -> folds -> training (all five folds, few epochs)
-> cross-validation evaluation and deployment parameters -> ensemble prediction ->
external-style evaluation -> CAM. It checks file contents along the way; it does not
check model accuracy.

Statistics use fixed synthetic probabilities with an estimable positive calibration slope;
the barely trained random-label model can legitimately fail the deployment fit gate.
Training, ensemble scoring and CAM replay use the actual model predictions.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'hemazoom.json'


def run(*args):
    print('$ python -m', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, '-B', '-m', *map(str, args)], cwd=ROOT, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--pretrained', default='null', help="'imagenet', a local densenet161 .pth file, or null")
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--workers', type=int, help='override preprocessing and data-loader workers; 0 runs serially')
    args = ap.parse_args(argv)
    if args.workers is not None and args.workers < 0:
        ap.error('--workers must be nonnegative')
    work = Path(args.work).resolve()
    data, prepared, runs, results = work / 'data', work / 'prepared', work / 'runs', work / 'results'
    pretrained = args.pretrained if args.pretrained == 'null' else json.dumps(args.pretrained)
    work.mkdir(parents=True, exist_ok=True)
    config = CONFIG
    if args.workers is not None:
        cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
        cfg['train']['num_workers'] = args.workers
        config = work / 'smoke_config.json'
        config.write_text(json.dumps(cfg, indent=2), encoding='utf-8')

    run('tests.make_synthetic', '--out', data, '--n', 12)
    run('preprocess.run', '--config', config, '--cases', data / 'cases.csv', '--images', data / 'images',
        '--masks', data / 'masks', '--out', prepared, '--workers', 2 if args.workers is None else args.workers)
    index = pd.read_csv(prepared / 'index.csv', dtype={'case_id': str})
    for cache in index.cache:
        with np.load(prepared / cache) as z:
            assert z['image'].shape == (3, 3, 224, 224) and z['image'].dtype == np.float16
            assert 0 <= z['image'].min() <= z['image'].max() <= 1
            assert z['lesion'].shape == (224, 224) and z['lesion'].max() > 0.5
    print(f'preprocessing ok: {len(index)} cases, volumes {index.volume_ml.min():.1f}-{index.volume_ml.max():.1f} mL')

    run('hemazoom.folds', '--config', config, '--cases', data / 'cases.csv', '--out', work / 'folds.csv')
    run('hemazoom.train', '--config', config, '--index', prepared / 'index.csv', '--folds', work / 'folds.csv',
        '--out', runs, '--device', args.device, '--set', f'train.max_epochs={args.epochs}',
        f'model.pretrained={pretrained}')
    for k in range(1, 6):
        saved = torch.load(runs / f'fold{k}' / 'model.pt', map_location='cpu', weights_only=True)
        assert 1 <= saved['epoch'] <= args.epochs

    # A statistical fixture with some errors avoids both a negative slope and complete separation.
    scores = 0.2 + 0.6 * index.label.to_numpy() + np.linspace(-0.05, 0.05, len(index))
    scores[:2] = 1 - scores[:2]
    scores = pd.Series(scores, index=index.case_id)
    stats_runs = work / 'statistics_fixture'
    for k in range(1, 6):
        dest = stats_runs / f'fold{k}'
        dest.mkdir(parents=True, exist_ok=True)
        for part in ('inner', 'outer'):
            frame = pd.read_csv(runs / f'fold{k}' / f'{part}_predictions.csv',
                                dtype={'case_id': str}, float_precision='round_trip')
            assert frame.p_he.between(0, 1).all()
            frame = frame[['case_id', 'label']].assign(p_he=frame.case_id.map(scores))
            frame.to_csv(dest / f'{part}_predictions.csv', index=False)
    print('statistics: fixed synthetic probability fixture; inference and CAM: actual trained predictions')
    run('evaluation.cross_validation', '--config', config, '--runs', stats_runs, '--index', prepared / 'index.csv',
        '--folds', work / 'folds.csv', '--out', results / 'cv')
    oof = pd.read_csv(results / 'cv' / 'oof_predictions.csv', dtype={'case_id': str}, float_precision='round_trip')
    assert len(oof) == len(index) and oof.p_he.between(0, 1).all()
    run('evaluation.volume_conditional', '--config', config, '--predictions', results / 'cv' / 'oof_predictions.csv',
        '--out', results / 'cv_volume', '--mode', 'development', '--tertiles')
    eq_cv = pd.read_csv(results / 'cv_volume' / 'equal_volume_concordance.csv')
    assert not eq_cv.empty

    # Verify hematoma-only masking produces exact zeros outside the mask and valid shapes.
    masked = work / 'prepared_masked'
    run('preprocess.run', '--config', config, '--cases', data / 'cases.csv', '--images', data / 'images',
        '--masks', data / 'masks', '--out', masked, '--workers', 2 if args.workers is None else args.workers,
        '--mask-outside-hematoma')
    m_idx = pd.read_csv(masked / 'index.csv', dtype={'case_id': str})
    with np.load(masked / m_idx.cache.iloc[0]) as z:
        assert z['image'].shape == (3, 3, 224, 224) and z['image'].min() == 0.0

    # Verify blind external prediction (without labels in index) followed by --labels merge.
    ext_index = prepared / 'index_blind.csv'
    index.drop(columns=['label']).to_csv(ext_index, index=False)
    run('hemazoom.predict', '--config', config, '--index', ext_index, '--runs', runs,
        '--out', results / 'external_predictions.csv', '--deployment', results / 'cv' / 'deployment.json',
        '--device', args.device)
    ext_pred = pd.read_csv(results / 'external_predictions.csv', dtype={'case_id': str})
    assert 'label' not in ext_pred
    run('evaluation.external', '--config', config, '--predictions', results / 'external_predictions.csv',
        '--deployment', results / 'cv' / 'deployment.json', '--labels', data / 'cases.csv',
        '--out', results / 'external')
    ext_metrics = json.loads((results / 'external' / 'metrics.json').read_text(encoding='utf-8'))
    assert 'calibration_intercept_ci_low' in ext_metrics['hemazoom']['raw']
    run('evaluation.cam', '--config', config, '--index', prepared / 'index.csv', '--folds', work / 'folds.csv',
        '--runs', runs, '--deployment', results / 'cv' / 'deployment.json', '--out', results / 'cam',
        '--device', args.device)
    summary = json.loads((results / 'cam' / 'summary.json').read_text(encoding='utf-8'))
    assert summary['n'] == len(index)
    print('SMOKE TEST PASSED')


if __name__ == '__main__':
    main()
