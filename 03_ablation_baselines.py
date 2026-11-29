"""
03_ablation_baselines.py
========================
Addresses Reviewer comments:

  3.6  Stronger baselines: majority-class, logistic regression, kNN, and an
       optional operational-feature baseline (see NOTE below).
  4.2  Ablation across spectral metrics, centrality metrics, the combined
       top-3 / top-4 sets, and the full 5-feature set.
  "show how feature augmentation helps" -> paired significance test between
       the 3F and 4F configurations on identical folds.

All preprocessing stays inside the pipeline, so no leakage (comment 3.2).
Feature sets here are FIXED a priori (not selected from data), so this script
is free of selection bias by construction.

NOTE ON THE OPERATIONAL-FEATURE BASELINE
----------------------------------------
A true operational-feature baseline (pre-contingency line loadings, bus
injections, PTDF/LODF sensitivities) cannot be built from the current
exports: Scenario*_CascadeSteps.xlsx stores only
[Event, Step, TrippedThisStep, Islands, ShedMW]. To add it you must first
export per-event operational quantities from the MATLAB cascade scripts,
then point OPERATIONAL_FILE below at that file. Until then the script runs
the topology-free baselines it can, and reports the gap honestly.

A graph-learning (GNN) baseline is deliberately NOT included: with 5 PEM
scenarios in the wind cases the sample count is far below what a GNN needs,
and a badly-trained GNN would be a straw-man comparison. State this as a
scope limitation in the paper rather than reporting a weak GNN number.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend: avoids Tkinter thread crashes when n_jobs=-1
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

from config import (CFG, ACTIVE_SCENARIO, FEATURE_SETS, ALL_FEATURES,
                    N_OUTER_SPLITS, N_REPEATS, RANDOM_STATE, N_JOBS,
                    GROUP_BY, OUTPUT_DIR)
from data_utils import load_dataset, get_group_vector, ensure_outdir

ensure_outdir(OUTPUT_DIR)

OPERATIONAL_FILE = None      # <-- set to a path once MATLAB exports it


def make_pipe(clf):
    return ImbPipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ('clf', clf),
    ])


def run_cv(X, y, clf, cv, groups_vec=None):
    """Returns per-fold accuracy, macro-F1 and AUC."""
    accs, f1s, aucs = [], [], []
    splits = cv.split(X, y, groups=groups_vec) if groups_vec is not None \
        else cv.split(X, y)
    for tr, te in splits:
        pipe = make_pipe(clone(clf))
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, average='macro'))
        try:
            aucs.append(roc_auc_score(y.iloc[te],
                                      pipe.predict_proba(X.iloc[te])[:, 1]))
        except (ValueError, AttributeError):
            aucs.append(np.nan)
    return np.array(accs), np.array(f1s), np.array(aucs)


def ci95(v):
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
    return v.mean() - h, v.mean() + h


def summarize(tag, accs, f1s, aucs, extra=None):
    lo_f1, hi_f1 = ci95(f1s)
    row = {
        'Configuration': tag,
        'Accuracy': accs.mean() * 100, 'Acc_SD': accs.std() * 100,
        'F1_macro': f1s.mean(), 'F1_SD': f1s.std(),
        'F1_CI_low': lo_f1, 'F1_CI_high': hi_f1,
        'AUC': np.nanmean(aucs), 'AUC_SD': np.nanstd(aucs),
    }
    if extra:
        row.update(extra)
    return row


if __name__ == '__main__':
    X_all, y, groups, audit = load_dataset(features=ALL_FEATURES)
    groups_vec = get_group_vector(groups, GROUP_BY)

    cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)

    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE,
                                n_jobs=N_JOBS)

    # ========================================================
    # 1. FEATURE ABLATION  (comment 4.2)
    # ========================================================
    print(f"\n{'='*66}\nFEATURE ABLATION - {CFG['label']}  (RF, repeated CV)\n{'='*66}")
    rows, fold_f1 = [], {}
    for tag, feats in FEATURE_SETS.items():
        feats = [f for f in feats if f in X_all.columns]
        if not feats:
            continue
        Xs = X_all[feats]
        a, f, u = run_cv(Xs, y, rf, cv)
        fold_f1[tag] = f
        rows.append(summarize(tag, a, f, u, {'n_features': len(feats),
                                             'features': ', '.join(feats)}))
        print(f"  {tag:24s} acc={a.mean()*100:5.2f}%  F1={f.mean():.4f}  "
              f"AUC={np.nanmean(u):.4f}")

    ablation = pd.DataFrame(rows)
    ablation.insert(0, 'Scenario', CFG['label'])
    p = os.path.join(OUTPUT_DIR, f"ablation_{ACTIVE_SCENARIO}.csv")
    ablation.to_csv(p, index=False)
    print(f"[saved] {p}")

    # ========================================================
    # 2. FEATURE AUGMENTATION 3F -> 4F, PAIRED TEST
    # ========================================================
    print("\n=== Feature augmentation significance (3F vs 4F, paired folds) ===")
    if 'Top-3 (3F)' in fold_f1 and 'Top-4 (4F)' in fold_f1:
        a3, a4 = fold_f1['Top-3 (3F)'], fold_f1['Top-4 (4F)']
        try:
            w_stat, w_p = stats.wilcoxon(a3, a4)
        except ValueError:
            w_stat, w_p = np.nan, 1.0
        t_stat, t_p = stats.ttest_rel(a4, a3)
        delta = a4.mean() - a3.mean()
        print(f"  mean F1 3F = {a3.mean():.4f}")
        print(f"  mean F1 4F = {a4.mean():.4f}")
        print(f"  delta      = {delta:+.4f}")
        print(f"  Wilcoxon p = {w_p:.4g}   paired t p = {t_p:.4g}")
        verdict = ("4F significantly better" if (t_p < 0.05 and delta > 0)
                   else "4F significantly worse" if (t_p < 0.05 and delta < 0)
                   else "no significant difference")
        print(f"  -> {verdict}")
        aug = pd.DataFrame([{
            'Scenario': CFG['label'], 'F1_3F': a3.mean(), 'F1_4F': a4.mean(),
            'Delta': delta, 'Wilcoxon_p': w_p, 'Paired_t_p': t_p,
            'Verdict': verdict}])
        p = os.path.join(OUTPUT_DIR, f"augmentation_test_{ACTIVE_SCENARIO}.csv")
        aug.to_csv(p, index=False)
        print(f"[saved] {p}")

    # ========================================================
    # 3. BASELINES  (comment 3.6)
    # ========================================================
    print(f"\n{'='*66}\nBASELINES - {CFG['label']}\n{'='*66}")
    top4 = [f for f in FEATURE_SETS['Top-4 (4F)'] if f in X_all.columns]
    X4 = X_all[top4]

    baselines = {
        'Majority class': DummyClassifier(strategy='most_frequent'),
        'Stratified random': DummyClassifier(strategy='stratified',
                                             random_state=RANDOM_STATE),
        'Logistic regression': LogisticRegression(max_iter=2000,
                                                  random_state=RANDOM_STATE),
        'kNN (k=15)': KNeighborsClassifier(n_neighbors=15),
        'Random Forest (proposed)': rf,
    }

    brows = []
    for tag, clf in baselines.items():
        a, f, u = run_cv(X4, y, clf, cv)
        brows.append(summarize(tag, a, f, u))
        print(f"  {tag:26s} acc={a.mean()*100:5.2f}%  F1={f.mean():.4f}  "
              f"AUC={np.nanmean(u):.4f}")

    # optional operational-feature baseline
    if OPERATIONAL_FILE and os.path.exists(OPERATIONAL_FILE):
        print("\n  [operational-feature baseline]")
        op = pd.read_excel(OPERATIONAL_FILE)
        merged = op.merge(groups.assign(_y=y), on=['Event', 'Scenario'],
                          how='inner')
        op_cols = [c for c in op.columns if c not in ('Event', 'Scenario')]
        Xop, yop = merged[op_cols], merged['_y']
        a, f, u = run_cv(Xop, yop, rf, cv)
        brows.append(summarize('Operational features only', a, f, u))
        print(f"  {'Operational features only':26s} acc={a.mean()*100:5.2f}%  "
              f"F1={f.mean():.4f}  AUC={np.nanmean(u):.4f}")
    else:
        print("\n  [operational-feature baseline SKIPPED - see NOTE at top of file]")

    base = pd.DataFrame(brows)
    base.insert(0, 'Scenario', CFG['label'])
    p = os.path.join(OUTPUT_DIR, f"baselines_{ACTIVE_SCENARIO}.csv")
    base.to_csv(p, index=False)
    print(f"[saved] {p}")

    # ========================================================
    # 4. ABLATION FIGURE (grayscale-safe, comment 4.4)
    # ========================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=400)
    hatches = ['//', '\\\\', 'xx', '..', '++']
    xs = np.arange(len(ablation))
    ax.bar(xs, ablation['F1_macro'], yerr=ablation['F1_SD'], capsize=4,
           color='0.75', edgecolor='black', linewidth=0.9)
    for bar, h in zip(ax.patches, hatches * 3):
        bar.set_hatch(h)
    ax.set_xticks(xs)
    ax.set_xticklabels(ablation['Configuration'], rotation=20, ha='right',
                       fontsize=8)
    ax.set_ylabel('Macro F1-score')
    ax.set_ylim(0.4, 1.0)
    ax.set_title(f"Feature ablation - {CFG['label']}", fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle=':')
    fig.tight_layout()
    fp = os.path.join(OUTPUT_DIR, f"ablation_{ACTIVE_SCENARIO}.png")
    fig.savefig(fp, dpi=400, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {fp}")

    print("\nDone. Change ACTIVE_SCENARIO in config.py and re-run for the others.")