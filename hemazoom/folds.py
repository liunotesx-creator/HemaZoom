"""Five-fold cross-validation split (with an inner validation split), or validation of a user-supplied split.

    python -m hemazoom.folds --config configs/hemazoom.json --cases labels.csv --out folds.csv

Output (and accepted input) is a long CSV with columns fold, case_id, part, where part is
outer_val, inner_train or inner_val. Outer folds: StratifiedKFold on cases sorted by
case_id; inner validation: StratifiedShuffleSplit of each outer training set with
random_state = seed + fold. Strata are the outcome label, or stratum:label when the
cases CSV provides an optional stratum column.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from hemazoom.config import load_config

PARTS = ('inner_train', 'inner_val', 'outer_val')


def fold_paths(runs, filename):
    folders = sorted(p for p in Path(runs).glob('fold*') if p.is_dir())
    if [p.name for p in folders] != [f'fold{k}' for k in range(1, 6)]:
        raise ValueError('exactly five fold directories (fold1 through fold5) are required')
    paths = [p / filename for p in folders]
    if not all(p.is_file() for p in paths):
        raise ValueError(f'all five folds must contain {filename}')
    return paths


def make_folds(cases, n_splits=5, seed=2026101101, inner_fraction=0.2):
    frame = cases.sort_values('case_id').reset_index(drop=True)
    strata = frame.label.astype(int).astype(str)
    if 'stratum' in frame:
        strata = frame.stratum.astype(str) + ':' + strata
    rows = []
    outer = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    for k, (train_idx, val_idx) in enumerate(outer.split(frame, strata), 1):
        train = frame.iloc[train_idx]
        inner = StratifiedShuffleSplit(1, test_size=inner_fraction, random_state=seed + k)
        ti, vi = next(inner.split(train, strata.iloc[train_idx]))
        for part, ids in [('outer_val', frame.case_id.iloc[val_idx]), ('inner_train', train.case_id.iloc[ti]),
                          ('inner_val', train.case_id.iloc[vi])]:
            rows += [dict(fold=k, case_id=c, part=part) for c in ids]
    folds = pd.DataFrame(rows)
    check_folds(folds, frame.case_id)
    return folds


def check_folds(folds, case_ids):
    if sorted(folds.fold.unique()) != list(range(1, 6)):
        raise ValueError('exactly five outer folds (1 through 5) are required')
    if folds[['case_id', 'part', 'fold']].isna().any().any() or folds.duplicated(['fold', 'case_id']).any():
        raise ValueError('missing or duplicate fold membership')
    everyone = set(case_ids)
    if len(everyone) != len(case_ids):
        raise ValueError('case identifiers must be unique')
    outer = folds[folds.part == 'outer_val']
    if sorted(outer.case_id) != sorted(everyone):
        raise ValueError('every case must be in exactly one outer validation fold')
    for k, group in folds.groupby('fold'):
        parts = {p: set(group.case_id[group.part == p]) for p in PARTS}
        if not all(parts.values()):
            raise ValueError('each fold must have nonempty training, inner and outer validation sets')
        if (parts['inner_train'] & parts['inner_val'] or parts['outer_val'] & (parts['inner_train'] | parts['inner_val'])
                or parts['inner_train'] | parts['inner_val'] | parts['outer_val'] != everyone):
            raise ValueError(f'fold {k}: parts overlap or do not cover all cases')


def read_folds(path, case_ids=None):
    folds = pd.read_csv(path, dtype={'case_id': str})
    if set(folds.part) - set(PARTS):
        raise ValueError(f'part must be one of {PARTS}')
    if case_ids is not None:
        check_folds(folds, case_ids)
    return {int(k): {p: set(g.case_id[g.part == p]) for p in PARTS} for k, g in folds.groupby('fold')}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--cases', required=True, help='CSV with case_id, label and optional stratum')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    fc = load_config(args.config)['folds']
    cases = pd.read_csv(args.cases, dtype={'case_id': str})
    folds = make_folds(cases, fc['n_splits'], fc['seed'], fc['inner_validation_fraction'])
    folds.to_csv(args.out, index=False)
    print(folds.groupby(['fold', 'part']).size().unstack().to_string())


if __name__ == '__main__':
    main()
