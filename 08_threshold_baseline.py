"""
08_threshold_baseline.py
========================
Single-feature threshold baselines: how much of the performance is already
present in one spectral metric, before any learning algorithm is applied?

For each feature, a decision rule of the form  "predict Class 1 if x > t"
(or "if x <= t", whichever is better) is fitted on each training fold by
scanning candidate thresholds and keeping the one that maximises macro F1
on that fold. The rule is then applied unchanged to the held-out fold.
This is the simplest possible classifier: one feature, one number, no
training beyond a threshold scan.

It also reports the mean and spread of the selected threshold across folds,
which gives an interpretable operating value for screening use.

Fast: no model fitting at all. Run with the same ACTIVE_SCENARIO as 01-04.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy import stats

from config import (CFG, ACTIVE_SCENARIO, ALL_FEATURES, N_OUTER_SPLITS,
                    N_REPEATS, RANDOM_STATE, OUTPUT_DIR)
from data_utils import load_dataset, ensure_outdir

ensure_outdir(OUTPUT_DIR)
MAX_CANDIDATES = 200


def fit_threshold(x, y):
    """Best (threshold, direction) by macro F1 on the training fold.
    direction = +1 means 'predict Class 1 when x > t'."""
    qs = np.linspace(0.01, 0.99, MAX_CANDIDATES)
    cands = np.unique(np.quantile(x, qs))
    best = (-1.0, cands[0], 1)
    for t in cands:
        for d in (1, -1):
            pred = ((x > t) if d == 1 else (x <= t)).astype(int)
            f = f1_score(y, pred, average='macro')
            if f > best[0]:
                best = (f, t, d)
    return best[1], best[2]


def ci95(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
    return v.mean() - h, v.mean() + h


if __name__ == '__main__':
    X, y, groups, audit = load_dataset(features=ALL_FEATURES)
    cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)
    splits = list(cv.split(X, y))

    print(f"\n{'='*74}\nSINGLE-FEATURE THRESHOLD BASELINES - {CFG['label']}\n{'='*74}")
    rows = []
    for feat in ALL_FEATURES:
        acc, f1s, auc, ths, dirs = [], [], [], [], []
        for tr, te in splits:
            xtr, ytr = X[feat].values[tr], y.values[tr]
            xte, yte = X[feat].values[te], y.values[te]
            t, d = fit_threshold(xtr, ytr)
            pred = ((xte > t) if d == 1 else (xte <= t)).astype(int)
            acc.append(accuracy_score(yte, pred))
            f1s.append(f1_score(yte, pred, average='macro'))
            try:
                auc.append(roc_auc_score(yte, d * xte))
            except ValueError:
                auc.append(np.nan)
            ths.append(t); dirs.append(d)
        lo, hi = ci95(f1s)
        mode_dir = 1 if np.mean(dirs) >= 0 else -1
        rows.append({
            'Feature': feat,
            'Rule': f"Class 1 if {feat} {'>' if mode_dir == 1 else '<='} t",
            'Accuracy': np.mean(acc) * 100,
            'F1_macro': np.mean(f1s), 'F1_CI_low': lo, 'F1_CI_high': hi,
            'AUC': np.nanmean(auc),
            'Threshold_mean': np.mean(ths), 'Threshold_SD': np.std(ths),
            'Direction_consistency': float(np.mean(np.array(dirs) == mode_dir)),
        })
        print(f"  {feat:15s} acc={np.mean(acc)*100:5.2f}%  F1={np.mean(f1s):.4f} "
              f"[{lo:.3f},{hi:.3f}]  AUC={np.nanmean(auc):.4f}  "
              f"t={np.mean(ths):.4f}+/-{np.std(ths):.4f}  "
              f"dir={'>' if mode_dir == 1 else '<='} "
              f"({100*np.mean(np.array(dirs)==mode_dir):.0f}% of folds)")

    df = pd.DataFrame(rows).sort_values('F1_macro', ascending=False)
    df.insert(0, 'Scenario', CFG['label'])
    p = os.path.join(OUTPUT_DIR, f"threshold_baseline_{ACTIVE_SCENARIO}.csv")
    df.to_csv(p, index=False)
    print(f"\n[saved] {p}")

    best = df.iloc[0]
    print(f"\nBest single-feature rule: {best['Rule']}")
    print(f"  threshold t = {best['Threshold_mean']:.4f} "
          f"(SD {best['Threshold_SD']:.4f} over {len(splits)} folds)")
    print(f"  macro F1 = {best['F1_macro']:.4f}, AUC = {best['AUC']:.4f}")
    print("\nCompare this against the tuned ensembles in benchmark_*.csv to state "
          "how much the learning algorithms add over a single threshold.")
