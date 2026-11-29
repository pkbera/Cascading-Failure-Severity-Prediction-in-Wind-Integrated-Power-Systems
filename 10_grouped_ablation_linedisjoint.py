"""
10_grouped_ablation_linedisjoint.py
===================================
Round-2 additions for Reviewer 3.

  (A) GROUPED ABLATION  (item 2 / Q4-1, second half)
      The five feature configurations of Table 7, re-run under
      StratifiedGroupKFold grouped by contingency instead of stratified CV.
      02_main_benchmark.py already produces the grouped MODEL comparison;
      this supplies the grouped ABLATION, which 03 does not.

  (B) LINE-DISJOINT N-2 CV  (item 3 / Q3-2 / Q5-3)
      Partitions the 41 LINES, not the 820 pairs. A pair enters the test
      partition only if BOTH its lines are held out, and the training
      partition only if NEITHER is; pairs with exactly one held-out line are
      discarded. That is what makes the split strictly line-disjoint, and it
      is why the test folds are small.

      The Event -> line-pair map is reconstructed from the MATLAB enumeration
          N2_list = nchoosek(in_service_base, 2)
      so Event e is row e of the lexicographic 2-combinations of 1..41.
      Python's itertools.combinations yields that identical order, so no
      extra MATLAB export is needed.

Uses this project's own config.py and data_utils.py: set ACTIVE_SCENARIO in
config.py and run, exactly as for scripts 01-08. Writes to OUTPUT_DIR.
"""
import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from config import (ACTIVE_SCENARIO, CFG, ALL_FEATURES, FEATURE_SETS,
                    N_OUTER_SPLITS, N_REPEATS, RANDOM_STATE, N_JOBS,
                    GROUP_BY, OUTPUT_DIR)
from data_utils import load_dataset, get_group_vector, ensure_outdir

ensure_outdir(OUTPUT_DIR)

N_LINES = 41          # in-service branches in case30_cascade
MIN_TEST = 20         # skip a line-disjoint fold with fewer test pairs than this
MIN_TRAIN = 50


# ---------------------------------------------------------------- helpers
def make_pipe(clf):
    """Identical to 03_ablation_baselines.make_pipe: all fitting inside the fold."""
    return ImbPipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ('clf', clf),
    ])


def ci95(v):
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
    return v.mean() - h, v.mean() + h


def fit_eval(X, y, tr, te, clf):
    pipe = make_pipe(clone(clf))
    pipe.fit(X.iloc[tr], y.iloc[tr])
    pred = pipe.predict(X.iloc[te])
    acc = accuracy_score(y.iloc[te], pred)
    f1 = f1_score(y.iloc[te], pred, average='macro')
    try:
        auc = roc_auc_score(y.iloc[te], pipe.predict_proba(X.iloc[te])[:, 1])
    except (ValueError, AttributeError):
        auc = np.nan
    return acc, f1, auc


def grouped_splits(X, y, groups_vec):
    """StratifiedGroupKFold repeated with different shuffles."""
    for rep in range(N_REPEATS):
        sgkf = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS, shuffle=True,
                                    random_state=RANDOM_STATE + rep)
        for tr, te in sgkf.split(X, y, groups=groups_vec):
            yield tr, te


# ------------------------------------------------------- (A) grouped ablation
def run_grouped_ablation(X_all, y, groups_vec):
    print(f"\n{'='*66}\n(A) Feature ablation under group-wise CV "
          f"(grouped by {GROUP_BY})\n{'='*66}")
    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                n_jobs=N_JOBS)
    rows = []
    for tag, feats in FEATURE_SETS.items():
        X = X_all[feats]
        accs, f1s, aucs = [], [], []
        for tr, te in grouped_splits(X, y, groups_vec):
            if len(np.unique(y.iloc[tr])) < 2 or len(np.unique(y.iloc[te])) < 2:
                continue
            a, f, u = fit_eval(X, y, tr, te, rf)
            accs.append(a); f1s.append(f); aucs.append(u)
        accs, f1s, aucs = map(np.array, (accs, f1s, aucs))
        lo, hi = ci95(f1s)
        rows.append({
            'Scenario': CFG['label'], 'CV': f'StratifiedGroup({GROUP_BY})',
            'Configuration': tag,
            'Accuracy': accs.mean() * 100, 'Acc_SD': accs.std() * 100,
            'F1_macro': f1s.mean(), 'F1_SD': f1s.std(),
            'F1_CI_low': lo, 'F1_CI_high': hi,
            'AUC': np.nanmean(aucs), 'AUC_SD': np.nanstd(aucs),
            'n_features': len(feats), 'n_folds': len(f1s),
            'features': ', '.join(feats),
        })
        print(f"  {tag:22s} F1={f1s.mean():.3f} [{lo:.3f},{hi:.3f}]  "
              f"Acc={accs.mean()*100:.2f}  folds={len(f1s)}")
    out = os.path.join(OUTPUT_DIR, f"ablation_grouped_{ACTIVE_SCENARIO}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[saved] {out}")


# --------------------------------------------------- (B) line-disjoint N-2
def event_to_pair_map(n_lines=N_LINES):
    """Event index (1-based) -> (line_i, line_j); matches MATLAB nchoosek order."""
    return {e: p for e, p in enumerate(combinations(range(1, n_lines + 1), 2), 1)}


def line_disjoint_splits(events, seed):
    rng = np.random.default_rng(seed)
    lines = np.arange(1, N_LINES + 1)
    rng.shuffle(lines)
    pair_of = event_to_pair_map()
    pairs = np.array([pair_of.get(int(e), (0, 0)) for e in events])

    for held_arr in np.array_split(lines, N_OUTER_SPLITS):
        held = set(held_arr.tolist())
        a = np.isin(pairs[:, 0], list(held))
        b = np.isin(pairs[:, 1], list(held))
        yield np.where(~a & ~b)[0], np.where(a & b)[0], len(held)


def run_line_disjoint(X_all, y, groups):
    print(f"\n{'='*66}\n(B) Line-disjoint N-2 cross-validation\n{'='*66}")
    feats = FEATURE_SETS['Top-4 (4F)']
    X = X_all[feats]
    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                n_jobs=N_JOBS)
    events = groups['Event'].values
    accs, f1s, aucs, ntr, nte, nheld = [], [], [], [], [], []

    for rep in range(N_REPEATS):
        for tr, te, n_held in line_disjoint_splits(events, RANDOM_STATE + rep):
            if len(te) < MIN_TEST or len(tr) < MIN_TRAIN:
                continue
            if len(np.unique(y.iloc[tr])) < 2 or len(np.unique(y.iloc[te])) < 2:
                continue
            a, f, u = fit_eval(X, y, tr, te, rf)
            accs.append(a); f1s.append(f); aucs.append(u)
            ntr.append(len(tr)); nte.append(len(te)); nheld.append(n_held)

    if not f1s:
        print("  no usable folds -- too few pairs survive the strict split")
        return
    accs, f1s, aucs = map(np.array, (accs, f1s, aucs))
    lo, hi = ci95(f1s)
    row = {
        'Scenario': CFG['label'], 'CV': 'LineDisjoint(N-2)',
        'Features': 'Top-4 (4F)',
        'Accuracy': accs.mean() * 100, 'Acc_SD': accs.std() * 100,
        'F1_macro': f1s.mean(), 'F1_SD': f1s.std(),
        'F1_CI_low': lo, 'F1_CI_high': hi,
        'AUC': np.nanmean(aucs), 'AUC_SD': np.nanstd(aucs),
        'n_folds': len(f1s), 'mean_train_n': np.mean(ntr),
        'mean_test_n': np.mean(nte), 'lines_held_out': np.mean(nheld),
    }
    print(f"  F1={f1s.mean():.3f} [{lo:.3f},{hi:.3f}]  Acc={accs.mean()*100:.2f}")
    print(f"  {len(f1s)} folds, mean train n={np.mean(ntr):.0f}, "
          f"mean test n={np.mean(nte):.0f}, {np.mean(nheld):.0f} lines held out")
    out = os.path.join(OUTPUT_DIR, f"linedisjoint_{ACTIVE_SCENARIO}.csv")
    pd.DataFrame([row]).to_csv(out, index=False)
    print(f"[saved] {out}")


# ------------------------------------------------------------------- main
if __name__ == '__main__':
    X_all, y, groups, audit = load_dataset(features=ALL_FEATURES)
    groups_vec = get_group_vector(groups, GROUP_BY)

    run_grouped_ablation(X_all, y, groups_vec)

    if ACTIVE_SCENARIO in ('n2load', 'n2wind'):
        run_line_disjoint(X_all, y, groups)
    else:
        print("\n(B) skipped: the line-disjoint split applies to N-2 only")

    print("\ndone")
