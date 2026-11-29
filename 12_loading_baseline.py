"""
12_loading_baseline.py
======================
Reviewer 3, item 7: a real operational baseline from line loadings.

Run AFTER the four *_loading_export.m scripts have written their
Scenario<i>_Loading_<tag>.xlsx files into the four data folders.

Compares, on IDENTICAL group-wise folds:
    (a) loading / overload-margin features only   (6F)
    (b) the two spectral metrics only             (2F)
    (c) both together                             (8F)

Set ACTIVE_SCENARIO in config.py and run, exactly as for scripts 01-10.
Writes loading_baseline_<scenario>.csv into OUTPUT_DIR.
"""
import os
import glob
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from config import (ACTIVE_SCENARIO, CFG, ALL_FEATURES,
                    N_OUTER_SPLITS, N_REPEATS, RANDOM_STATE, N_JOBS,
                    GROUP_BY, OUTPUT_DIR)
from data_utils import load_dataset, get_group_vector, ensure_outdir

ensure_outdir(OUTPUT_DIR)

LOAD_FEATS = ['Lmax', 'Lmean', 'Lstd', 'Lp90', 'Nabove80', 'MinMargin']
LOAD2_FEATS = ['Lmax', 'Lmean']          # size-matched to the spectral pair
SPEC_FEATS = ['SpecR_Post', 'NatC_Post']

# the suffix the MATLAB export used, per scenario
TAG = {'n1load': 'load_n1', 'n2load': 'load_n2',
       'n1wind': 'wind_n1', 'n2wind': 'wind_n2'}[ACTIVE_SCENARIO]


def read_loading():
    """Concatenate the per-scenario Loading workbooks, tagging Scenario."""
    base = CFG['base_path']
    pat = os.path.join(base, f'Scenario*_Loading_{TAG}.xlsx')
    files = sorted(glob.glob(pat),
                   key=lambda p: int(os.path.basename(p).split('_')[0]
                                     .replace('Scenario', '')))
    if not files:
        raise FileNotFoundError(
            f'No loading exports found matching:\n  {pat}\n'
            f'Run {TAG}_loading_export.m in that folder first.')
    frames = []
    for f in files:
        i = int(os.path.basename(f).split('_')[0].replace('Scenario', ''))
        d = pd.read_excel(f)
        d['Scenario'] = i
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    print(f'  loading exports: {len(files)} files, {len(out)} rows')
    return out


def make_pipe(clf):
    return ImbPipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ('clf', clf),
    ])


def ci95(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
    return v.mean() - h, v.mean() + h


def evaluate(X, y, groups_vec, feats, label, rows):
    Xs = X[feats]
    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                n_jobs=N_JOBS)
    accs, f1s = [], []
    for rep in range(N_REPEATS):
        sgkf = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS, shuffle=True,
                                    random_state=RANDOM_STATE + rep)
        for tr, te in sgkf.split(Xs, y, groups=groups_vec):
            if len(np.unique(y.iloc[tr])) < 2 or len(np.unique(y.iloc[te])) < 2:
                continue
            p = make_pipe(clone(rf))
            p.fit(Xs.iloc[tr], y.iloc[tr])
            pred = p.predict(Xs.iloc[te])
            accs.append(accuracy_score(y.iloc[te], pred))
            f1s.append(f1_score(y.iloc[te], pred, average='macro'))
    f1s = np.array(f1s); accs = np.array(accs)
    lo, hi = ci95(f1s)
    print(f'  {label:28s} F1={f1s.mean():.3f} [{lo:.3f},{hi:.3f}]  '
          f'Acc={accs.mean()*100:.2f}  folds={len(f1s)}')
    rows.append({'Scenario': CFG['label'], 'FeatureSet': label,
                 'n_features': len(feats),
                 'F1_macro': f1s.mean(), 'F1_CI_low': lo, 'F1_CI_high': hi,
                 'Accuracy': accs.mean() * 100, 'n_folds': len(f1s),
                 'features': ', '.join(feats)})


if __name__ == '__main__':
    print(f'\n=== {CFG["label"]} : loading baseline, grouped by {GROUP_BY} ===')

    X, y, groups, audit = load_dataset(features=ALL_FEATURES)
    load_df = read_loading()

    # join on (Scenario, Event) when the main loader exposes Scenario,
    # otherwise on Event alone
    key = ['Scenario', 'Event'] if 'Scenario' in groups.columns else ['Event']
    left = groups[key].reset_index(drop=True)
    merged = left.merge(load_df, on=key, how='left')
    if len(merged) != len(left):
        raise RuntimeError('join changed row count; check the Event mapping')

    missing = merged[LOAD_FEATS].isna().any(axis=1)
    print(f'  joined on {key}; {missing.sum()} rows with missing loading data')

    Xfull = pd.concat([X.reset_index(drop=True),
                       merged[LOAD_FEATS].reset_index(drop=True)], axis=1)
    keep = ~missing.values
    Xfull = Xfull[keep].reset_index(drop=True)
    y2 = y[keep].reset_index(drop=True)
    gv = np.asarray(get_group_vector(groups, GROUP_BY))[keep]
    print(f'  usable rows: {len(Xfull)} of {len(X)}')

    rows = []
    evaluate(Xfull, y2, gv, LOAD_FEATS, 'Loading only (6F)', rows)
    evaluate(Xfull, y2, gv, SPEC_FEATS, 'Spectral only (2F)', rows)
    evaluate(Xfull, y2, gv, LOAD_FEATS + SPEC_FEATS, 'Loading + spectral (8F)', rows)
    # size-matched comparison: two loading features against the two spectral ones
    evaluate(Xfull, y2, gv, LOAD2_FEATS, 'Loading only (2F)', rows)
    evaluate(Xfull, y2, gv, LOAD2_FEATS + SPEC_FEATS, 'Loading 2F + spectral (4F)', rows)

    out = os.path.join(OUTPUT_DIR, f'loading_baseline_{ACTIVE_SCENARIO}.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'[saved] {out}\n')
