"""
07_resampling_ablation.py
=========================
Answers the question "how were the synthetic samples validated or bounded?"
with evidence rather than argument.

Produces two things per scenario:

  (1) A RESAMPLING ABLATION comparing four strategies under identical folds:
        - No resampling            (imbalanced training data, as-is)
        - Class-weighted RF        (cost-sensitive, no synthetic data at all)
        - Random oversampling      (duplicates real minority rows, no interpolation)
        - SMOTE, k=3               (the strategy used in the paper)
      If SMOTE is neither better nor worse than the alternatives, the reported
      results do not depend on synthetic data, which is the strongest available
      answer to the reviewer.

  (2) A SYNTHETIC SAMPLE AUDIT for one representative training fold: how many
      synthetic points are created, what share of the resampled training set
      they constitute, and the per-feature range of the synthetic points
      against the range of the real minority points they were built from.
      SMOTE forms convex combinations of a point and one of its k nearest
      like-class neighbours, so every synthetic value is bounded by the
      observed minority range; the audit demonstrates this numerically.

Run AFTER 01 and with the same ACTIVE_SCENARIO in config.py.
Cheap: Random Forest only, no hyperparameter search.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')

from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_recall_fscore_support)
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

from config import (CFG, ACTIVE_SCENARIO, FEATURE_SETS, ALL_FEATURES,
                    N_OUTER_SPLITS, N_REPEATS, RANDOM_STATE, N_JOBS, OUTPUT_DIR)
from data_utils import load_dataset, ensure_outdir

ensure_outdir(OUTPUT_DIR)
K_NEIGHBORS = 3


def rf(balanced=False):
    return RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                  n_jobs=N_JOBS,
                                  class_weight='balanced' if balanced else None)


def build(strategy):
    steps = [('scaler', PowerTransformer(method='yeo-johnson'))]
    if strategy == 'SMOTE (k=3)':
        steps.append(('res', SMOTE(random_state=RANDOM_STATE,
                                   k_neighbors=K_NEIGHBORS)))
        steps.append(('clf', rf()))
    elif strategy == 'Random oversampling':
        steps.append(('res', RandomOverSampler(random_state=RANDOM_STATE)))
        steps.append(('clf', rf()))
    elif strategy == 'Class-weighted RF':
        steps.append(('clf', rf(balanced=True)))
    elif strategy == 'No resampling':
        steps.append(('clf', rf()))
    else:
        raise ValueError(strategy)
    return ImbPipeline(steps)


def ci95(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
    return v.mean() - h, v.mean() + h


def run(X, y, strategy, cv):
    acc, f1s, auc, r0, r1 = [], [], [], [], []
    for tr, te in cv.split(X, y):
        pipe = build(strategy)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[te])
        acc.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, average='macro'))
        try:
            auc.append(roc_auc_score(y.iloc[te],
                                     pipe.predict_proba(X.iloc[te])[:, 1]))
        except ValueError:
            auc.append(np.nan)
        _, rec, _, _ = precision_recall_fscore_support(
            y.iloc[te], pred, labels=[0, 1], zero_division=0)
        r0.append(rec[0]); r1.append(rec[1])
    lo, hi = ci95(f1s)
    return {'Strategy': strategy,
            'Accuracy': np.mean(acc) * 100,
            'F1_macro': np.mean(f1s), 'F1_SD': np.std(f1s),
            'F1_CI_low': lo, 'F1_CI_high': hi,
            'AUC': np.nanmean(auc),
            'Recall_C0': np.mean(r0), 'Recall_C1': np.mean(r1)}


def audit(X, y, features):
    """Synthetic-sample audit on one representative training fold."""
    tr, _ = next(iter(StratifiedKFold(n_splits=N_OUTER_SPLITS, shuffle=True,
                                      random_state=RANDOM_STATE).split(X, y)))
    Xtr, ytr = X.iloc[tr], y.iloc[tr]

    pt = PowerTransformer(method='yeo-johnson').fit(Xtr)
    Xt = pt.transform(Xtr)
    n_before = len(Xt)

    sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=K_NEIGHBORS)
    Xr, yr = sm.fit_resample(Xt, ytr)
    n_syn = len(Xr) - n_before

    counts = ytr.value_counts()
    minority = int(counts.idxmin())
    n_real_min = int(counts.min())

    # synthetic rows are appended after the originals by imblearn
    syn = pt.inverse_transform(Xr[n_before:]) if n_syn else np.empty((0, len(features)))
    real_min = Xtr[ytr == minority].values

    rows = []
    for j, f in enumerate(features):
        rmin, rmax = real_min[:, j].min(), real_min[:, j].max()
        if n_syn:
            smin, smax = syn[:, j].min(), syn[:, j].max()
            inside = bool(smin >= rmin - 1e-9 and smax <= rmax + 1e-9)
        else:
            smin = smax = np.nan; inside = True
        rows.append({'Feature': f,
                     'Real_min': rmin, 'Real_max': rmax,
                     'Synth_min': smin, 'Synth_max': smax,
                     'Within_real_range': inside})

    info = {'minority_class': minority,
            'real_minority_in_fold': n_real_min,
            'synthetic_created': n_syn,
            'resampled_train_size': len(Xr),
            'synthetic_share_pct': 100.0 * n_syn / len(Xr),
            'synthetic_share_of_minority_pct':
                100.0 * n_syn / max(n_syn + n_real_min, 1)}
    return pd.DataFrame(rows), info


if __name__ == '__main__':
    feats = [f for f in FEATURE_SETS['Top-4 (4F)'] if f in ALL_FEATURES]
    X, y, groups, a = load_dataset(features=ALL_FEATURES)
    X = X[feats]

    cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)

    print(f"\n{'='*70}\nRESAMPLING ABLATION - {CFG['label']} (RF, 4 features)\n{'='*70}")
    rows = []
    for strat in ['No resampling', 'Class-weighted RF',
                  'Random oversampling', 'SMOTE (k=3)']:
        r = run(X, y, strat, cv)
        rows.append(r)
        print(f"  {strat:22s} acc={r['Accuracy']:5.2f}%  "
              f"F1={r['F1_macro']:.4f} [{r['F1_CI_low']:.3f},{r['F1_CI_high']:.3f}]  "
              f"AUC={r['AUC']:.4f}  rec0={r['Recall_C0']:.3f} rec1={r['Recall_C1']:.3f}")

    df = pd.DataFrame(rows); df.insert(0, 'Scenario', CFG['label'])
    p = os.path.join(OUTPUT_DIR, f"resampling_ablation_{ACTIVE_SCENARIO}.csv")
    df.to_csv(p, index=False); print(f"[saved] {p}")

    base = df[df.Strategy == 'No resampling'].F1_macro.values[0]
    sm = df[df.Strategy == 'SMOTE (k=3)'].F1_macro.values[0]
    print(f"\n  SMOTE - no resampling = {sm-base:+.4f} macro F1")

    print(f"\n{'='*70}\nSYNTHETIC SAMPLE AUDIT (one training fold)\n{'='*70}")
    adf, info = audit(X, y, feats)
    for k, v in info.items():
        print(f"  {k:34s} {v:.2f}" if isinstance(v, float) else f"  {k:34s} {v}")
    print()
    print(adf.to_string(index=False))
    if adf.Within_real_range.all():
        print("\n  All synthetic feature values lie within the observed range of the\n"
              "  real minority-class samples, as convex interpolation guarantees.")
    else:
        print("\n  [warn] some synthetic values fall outside the real range - "
              "check the transform.")

    adf.insert(0, 'Scenario', CFG['label'])
    p = os.path.join(OUTPUT_DIR, f"smote_audit_{ACTIVE_SCENARIO}.csv")
    adf.to_csv(p, index=False); print(f"[saved] {p}")
    pd.DataFrame([{**{'Scenario': CFG['label']}, **info}]).to_csv(
        os.path.join(OUTPUT_DIR, f"smote_audit_info_{ACTIVE_SCENARIO}.csv"),
        index=False)

    print("\nRe-run with each ACTIVE_SCENARIO, then report the four rows per "
          "scenario in the response letter.")