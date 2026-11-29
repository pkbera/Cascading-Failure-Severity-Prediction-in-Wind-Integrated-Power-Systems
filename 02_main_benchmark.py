"""
02_main_benchmark.py   (v2 - performance and grid fixes)
========================================================
Main model benchmark. Addresses Reviewer comments:

  3.1  Feature selection performed INSIDE each outer training fold, never on
       the full dataset. Selection stability across folds is logged.
  3.2  Scaling and SMOTE live inside an imblearn Pipeline, so they are fitted
       only on training folds; validation folds keep their original
       (imbalanced) distribution.
  3.3  Group-wise CV by contingency event or operating scenario.
  3.4  RepeatedStratifiedKFold with 95% confidence intervals.
  3.7  Paired significance tests (Wilcoxon + Nadeau-Bengio corrected
       resampled t-test) with Holm correction.
  4.3  Aggregated confusion matrices and class-wise precision/recall.
  4.6  Training and per-sample inference runtime.

CHANGES IN v2
-------------
1. Feature selection now runs ONCE PER OUTER TRAINING FOLD instead of inside
   the hyperparameter search. It is still strictly leak-free (the selector
   never sees the outer test fold), but it no longer refits an RF plus
   permutation importance for every hyperparameter candidate. This cuts the
   number of pipeline fits by roughly a factor of 40.
2. Hyperparameter grids are now SIZE-AWARE: shallow, small-capacity spaces
   for the small wind datasets, wider spaces for the large load datasets.
   Depth/leaf values that cannot be justified on 3-5 features have been
   removed.
3. SMOTE and class_weight/scale_pos_weight no longer both correct the class
   imbalance. Since SMOTE balances the training fold, the class-reweighting
   hyperparameters have been dropped from the grids.
"""
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend: avoids Tkinter thread crashes when n_jobs=-1
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     StratifiedGroupKFold, RandomizedSearchCV,
                                     train_test_split)
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, precision_recall_fscore_support)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

from config import (CFG, ACTIVE_SCENARIO, ALL_FEATURES,
                    N_OUTER_SPLITS, N_REPEATS, N_INNER_SPLITS, N_ITER_SEARCH,
                    RANDOM_STATE, N_JOBS, GROUP_BY, OUTPUT_DIR)
from data_utils import load_dataset, get_group_vector, ensure_outdir

ensure_outdir(OUTPUT_DIR)

try:
    import xgboost as xgb; XGB = True
except ImportError:
    XGB = False
try:
    import lightgbm as lgb; LGB = True
except ImportError:
    LGB = False
try:
    import catboost as cb; CB = True
except ImportError:
    CB = False

SMALL_DATASET_CUTOFF = 1000          # below this, use the compact grids


# ============================================================
# FEATURE SELECTOR  (fitted once per outer training fold)
# ============================================================
class PermutationTopK(BaseEstimator, TransformerMixin):
    """Selects the top-k features by permutation importance.

    Fitted on the outer TRAINING fold only. An internal hold-out split is
    used to measure importance, so no outer-test label ever informs the
    selection (Reviewer comment 3.1).
    """

    def __init__(self, k=3, random_state=42, n_repeats=10):
        self.k = k
        self.random_state = random_state
        self.n_repeats = n_repeats

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_feat = X.shape[1]
        if self.k >= n_feat:
            self.selected_idx_ = np.arange(n_feat)
            self.importances_ = np.full(n_feat, np.nan)
            return self

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.random_state)

        est = RandomForestClassifier(n_estimators=300,
                                     random_state=self.random_state, n_jobs=N_JOBS)
        est.fit(X_tr, y_tr)
        pi = permutation_importance(est, X_val, y_val, n_repeats=self.n_repeats,
                                    random_state=self.random_state,
                                    n_jobs=N_JOBS, scoring='f1_macro')
        self.importances_ = pi.importances_mean
        self.selected_idx_ = np.argsort(pi.importances_mean)[::-1][:self.k]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_idx_]


# ============================================================
# SIZE-AWARE MODEL ZOO
# ============================================================
def build_models(n_samples, n_features):
    """Grids scale with dataset size.

    Rationale: with 3-5 features and only ~190 usable events in the wind N-1
    case, deep trees and large leaf counts cannot be justified and simply
    memorise the training fold. Class-reweighting hyperparameters are omitted
    because SMOTE already balances the training data.
    """
    small = n_samples < SMALL_DATASET_CUTOFF

    n_est = [200, 300, 500] if small else [300, 500, 750]
    leaf = [2, 4, 8] if small else [1, 2, 4]
    depth_tree = [None, 5, 10] if small else [None, 10, 25]
    depth_boost = [2, 3, 4] if small else [3, 5, 8]

    m = {
        'RF': (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS), {
            'clf__n_estimators': n_est,
            'clf__max_depth': depth_tree,
            'clf__min_samples_split': [2, 5, 10],
            'clf__min_samples_leaf': leaf,
            'clf__max_features': ['sqrt', None],
        }),
        'GB': (GradientBoostingClassifier(random_state=RANDOM_STATE), {
            'clf__n_estimators': n_est,
            'clf__learning_rate': [0.03, 0.05, 0.1],
            'clf__max_depth': depth_boost,
            'clf__subsample': [0.7, 0.85, 1.0],
            'clf__min_samples_leaf': leaf,
        }),
        'Ada': (AdaBoostClassifier(random_state=RANDOM_STATE), {
            'clf__n_estimators': n_est,
            'clf__learning_rate': [0.03, 0.1, 0.5],
        }),
    }
    if XGB:
        m['XGB'] = (xgb.XGBClassifier(random_state=RANDOM_STATE,
                                      eval_metric='logloss', verbosity=0,
                                      n_jobs=N_JOBS), {
            'clf__n_estimators': n_est,
            'clf__max_depth': depth_boost,
            'clf__learning_rate': [0.05, 0.1],
            'clf__subsample': [0.7, 0.9, 1.0],
            'clf__colsample_bytree': [0.7, 1.0],
            'clf__min_child_weight': [1, 5] if small else [1, 3],
            'clf__reg_lambda': [1, 3, 5],
        })
    if LGB:
        # num_leaves must stay well below 2**max_depth and below n_samples
        leaves = [7, 15, 31] if small else [31, 63, 127]
        m['LGBM'] = (lgb.LGBMClassifier(random_state=RANDOM_STATE, verbose=-1,
                                        n_jobs=N_JOBS), {
            'clf__n_estimators': n_est,
            'clf__learning_rate': [0.05, 0.1],
            'clf__num_leaves': leaves,
            'clf__max_depth': depth_boost + [-1],
            'clf__min_child_samples': [10, 20] if small else [20, 40],
            'clf__subsample': [0.8, 1.0],
        })
    if CB:
        m['Cat'] = (cb.CatBoostClassifier(random_state=RANDOM_STATE, verbose=0,
                                          thread_count=1), {
            'clf__iterations': n_est,
            'clf__depth': depth_boost,        # CatBoost hard-caps at 16
            'clf__learning_rate': [0.05, 0.1],
            'clf__l2_leaf_reg': [1, 3, 5],
        })
    return m


def make_pipeline(clf):
    """Scaler -> SMOTE -> classifier.

    Feature selection is NOT in this pipeline; it is applied once per outer
    training fold before the search (see evaluate()). Everything that remains
    here is still fitted on training folds only.
    """
    return ImbPipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ('clf', clf),
    ])


# ============================================================
# EVALUATION DRIVER
# ============================================================
def evaluate(X, y, groups_vec, cv, cv_name, k_features, feature_names):
    models = build_models(len(X), X.shape[1])
    rows, fold_scores, cms, selection_log = [], {}, {}, []

    splits = list(cv.split(X, y, groups=groups_vec)) if groups_vec is not None \
        else list(cv.split(X, y))

    # ---- selection once per outer fold, shared by every model ----
    fold_selection = []
    for fold_i, (tr, te) in enumerate(splits):
        if k_features is not None and k_features < X.shape[1]:
            sel = PermutationTopK(k=k_features, random_state=RANDOM_STATE)
            sel.fit(X.iloc[tr], y.iloc[tr])
            idx = sel.selected_idx_
        else:
            idx = np.arange(X.shape[1])
        fold_selection.append(idx)
        selection_log.append({
            'fold': fold_i,
            'selected': ', '.join(np.array(feature_names)[idx])
        })

    for name, (clf, space) in models.items():
        accs, f1s, aucs = [], [], []
        prec0, rec0, prec1, rec1 = [], [], [], []
        cm_total = np.zeros((2, 2), dtype=int)
        fit_times, pred_times = [], []

        for fold_i, (tr, te) in enumerate(splits):
            idx = fold_selection[fold_i]
            cols = [feature_names[i] for i in idx]
            X_tr, X_te = X.iloc[tr][cols], X.iloc[te][cols]
            y_tr, y_te = y.iloc[tr], y.iloc[te]

            pipe = make_pipeline(clone(clf))
            inner = StratifiedKFold(n_splits=N_INNER_SPLITS, shuffle=True,
                                    random_state=RANDOM_STATE)
            search = RandomizedSearchCV(pipe, space, n_iter=N_ITER_SEARCH,
                                        scoring='f1_macro', cv=inner,
                                        random_state=RANDOM_STATE, n_jobs=N_JOBS,
                                        verbose=0, error_score='raise')

            t0 = time.perf_counter()
            search.fit(X_tr, y_tr)
            fit_times.append(time.perf_counter() - t0)

            best = search.best_estimator_

            t0 = time.perf_counter()
            y_pred = best.predict(X_te)
            pred_times.append((time.perf_counter() - t0) / max(len(X_te), 1))

            y_prob = best.predict_proba(X_te)[:, 1]

            accs.append(accuracy_score(y_te, y_pred))
            f1s.append(f1_score(y_te, y_pred, average='macro'))
            try:
                aucs.append(roc_auc_score(y_te, y_prob))
            except ValueError:
                aucs.append(np.nan)

            p, r, _, _ = precision_recall_fscore_support(
                y_te, y_pred, labels=[0, 1], zero_division=0)
            prec0.append(p[0]); rec0.append(r[0])
            prec1.append(p[1]); rec1.append(r[1])
            cm_total += confusion_matrix(y_te, y_pred, labels=[0, 1])

        def ci95(v):
            v = np.asarray(v, dtype=float)
            v = v[~np.isnan(v)]
            if len(v) < 2:
                return (np.nan, np.nan)
            h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1)
            return (v.mean() - h, v.mean() + h)

        acc_lo, acc_hi = ci95(accs)
        f1_lo, f1_hi = ci95(f1s)
        auc_lo, auc_hi = ci95(aucs)

        rows.append({
            'CV': cv_name, 'Model': name, 'Features': k_features or X.shape[1],
            'Accuracy': np.mean(accs) * 100, 'Acc_SD': np.std(accs) * 100,
            'Acc_CI_low': acc_lo * 100, 'Acc_CI_high': acc_hi * 100,
            'F1_macro': np.mean(f1s), 'F1_SD': np.std(f1s),
            'F1_CI_low': f1_lo, 'F1_CI_high': f1_hi,
            'AUC': np.nanmean(aucs), 'AUC_SD': np.nanstd(aucs),
            'AUC_CI_low': auc_lo, 'AUC_CI_high': auc_hi,
            'Prec_C0': np.mean(prec0), 'Recall_C0': np.mean(rec0),
            'Prec_C1': np.mean(prec1), 'Recall_C1': np.mean(rec1),
            'FitTime_s': np.mean(fit_times),
            'PredTime_ms_per_sample': np.mean(pred_times) * 1000,
        })
        pd.DataFrame(cm_total, index=['true0', 'true1'],
                     columns=['pred0', 'pred1']).to_csv(os.path.join(
            OUTPUT_DIR, f"cm_{ACTIVE_SCENARIO}_{name}_{k_features}F_"
                        f"{'grouped' if groups_vec is not None else 'stratified'}.csv"))
        fold_scores[name] = f1s
        cms[name] = cm_total
        print(f"  {name:5s} acc={np.mean(accs)*100:5.2f}%  "
              f"F1={np.mean(f1s):.4f}  AUC={np.nanmean(aucs):.4f}  "
              f"fit={np.mean(fit_times):.1f}s  "
              f"pred={np.mean(pred_times)*1000:.4f}ms/sample")

    return pd.DataFrame(rows), fold_scores, cms, pd.DataFrame(selection_log)


# ============================================================
# SIGNIFICANCE TESTING  (comment 3.7)
# ============================================================
def corrected_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV.
    The naive paired t-test is anti-conservative because folds overlap."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if n < 2 or np.allclose(d, 0):
        return np.nan, 1.0
    var = d.var(ddof=1)
    if var == 0:
        return np.nan, 1.0
    corrected_var = var * (1.0 / n + n_test / max(n_train, 1))
    t = d.mean() / np.sqrt(corrected_var)
    p = 2 * (1 - stats.t.cdf(abs(t), n - 1))
    return t, p


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    m = len(pvals)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def pairwise_tests(fold_scores, n_train, n_test):
    names = list(fold_scores)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = fold_scores[names[i]], fold_scores[names[j]]
            try:
                _, w_p = stats.wilcoxon(a, b)
            except ValueError:
                w_p = 1.0
            t_stat, t_p = corrected_ttest(a, b, n_train, n_test)
            rows.append({'Model_A': names[i], 'Model_B': names[j],
                         'MeanF1_A': np.mean(a), 'MeanF1_B': np.mean(b),
                         'Diff': np.mean(a) - np.mean(b),
                         'Wilcoxon_p': w_p, 'CorrTtest_t': t_stat,
                         'CorrTtest_p': t_p})
    df = pd.DataFrame(rows)
    if len(df):
        df['CorrTtest_p_holm'] = holm(df['CorrTtest_p'].fillna(1.0).values)
        df['Significant_0.05'] = df['CorrTtest_p_holm'] < 0.05
    return df


# ============================================================
# PLOTTING  (grayscale-safe, comment 4.4)
# ============================================================
def plot_confusions(cms, tag):
    n = len(cms)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.2 * nrow), dpi=400)
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, cm) in zip(axes, cms.items()):
        cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap='Greys', vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]}\n({cmn[r, c]*100:.1f}%)",
                        ha='center', va='center', fontsize=8,
                        color='white' if cmn[r, c] > 0.5 else 'black')
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred 0', 'Pred 1'], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(['True 0', 'True 1'], fontsize=8)
    for ax in axes[len(cms):]:
        ax.axis('off')
    fig.suptitle(f"Confusion matrices - {CFG['label']} ({tag})", fontsize=11)
    fig.tight_layout()
    p = os.path.join(OUTPUT_DIR, f"confusion_{ACTIVE_SCENARIO}_{tag}.png")
    fig.savefig(p, dpi=400, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {p}")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    X, y, groups, audit = load_dataset(features=ALL_FEATURES)
    groups_vec = get_group_vector(groups, GROUP_BY)
    feature_names = list(X.columns)

    size_tag = "compact (small-n)" if len(X) < SMALL_DATASET_CUTOFF else "wide (large-n)"
    print(f"\nDataset size = {len(X)} -> using {size_tag} hyperparameter grids")

    all_results, all_tests = [], []

    for k in (3, 4):
        print(f"\n{'='*66}\nTop-{k} features, fold-wise selection, "
              f"repeated stratified CV\n{'='*66}")
        cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS,
                                     n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE)
        res, folds, cms, sel = evaluate(X, y, None, cv, 'RepeatedStratified',
                                        k, feature_names)
        all_results.append(res)
        plot_confusions(cms, f"{k}F_stratified")

        n_test = len(X) // N_OUTER_SPLITS
        tests = pairwise_tests(folds, len(X) - n_test, n_test)
        tests.insert(0, 'Features', k)
        tests.insert(0, 'CV', 'RepeatedStratified')
        all_tests.append(tests)

        if len(sel):
            sp = os.path.join(OUTPUT_DIR,
                              f"selection_stability_{ACTIVE_SCENARIO}_{k}F.csv")
            sel.to_csv(sp, index=False)
            print(f"[saved] {sp}")
            print("\nSelection stability (subset chosen per fold):")
            print(sel['selected'].value_counts().head(10))

        # ---------- grouped CV (comments 3.3, 5.4, 7.4) ----------
        print(f"\n--- Group-wise CV (grouped by {GROUP_BY}) ---")
        gcv = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS, shuffle=True,
                                   random_state=RANDOM_STATE)
        gres, gfolds, gcms, _ = evaluate(X, y, groups_vec, gcv,
                                         f'StratifiedGroup({GROUP_BY})',
                                         k, feature_names)
        all_results.append(gres)
        plot_confusions(gcms, f"{k}F_grouped")

        gtests = pairwise_tests(gfolds, len(X) - n_test, n_test)
        gtests.insert(0, 'Features', k)
        gtests.insert(0, 'CV', f'StratifiedGroup({GROUP_BY})')
        all_tests.append(gtests)

    results = pd.concat(all_results, ignore_index=True)
    results.insert(0, 'Scenario', CFG['label'])
    rp = os.path.join(OUTPUT_DIR, f"benchmark_{ACTIVE_SCENARIO}.csv")
    results.to_csv(rp, index=False)
    print(f"\n[saved] {rp}")

    tests = pd.concat(all_tests, ignore_index=True)
    tests.insert(0, 'Scenario', CFG['label'])
    tp = os.path.join(OUTPUT_DIR, f"significance_{ACTIVE_SCENARIO}.csv")
    tests.to_csv(tp, index=False)
    print(f"[saved] {tp}")

    # ---------- feature augmentation 3F vs 4F ----------
    print("\n=== Feature augmentation: 3F vs 4F (stratified CV) ===")
    aug = results[results['CV'] == 'RepeatedStratified']
    piv = aug.pivot_table(index='Model', columns='Features',
                          values=['Accuracy', 'F1_macro', 'AUC'])
    print(piv.round(4))
    ap = os.path.join(OUTPUT_DIR, f"augmentation_{ACTIVE_SCENARIO}.csv")
    piv.to_csv(ap)
    print(f"[saved] {ap}")

    print("\nDone. Change ACTIVE_SCENARIO in config.py and re-run for the others.")