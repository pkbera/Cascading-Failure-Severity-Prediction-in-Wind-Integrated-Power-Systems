"""
04_interpretability.py
======================
Addresses Reviewer comments:

  3.1 / "perform feature selection ON TRAIN DATA NOT COMPLETE DATA"
       Permutation importance is computed fold-wise: the model is fitted on
       the training fold only, and importance is measured on the held-out
       fold. Importances are then aggregated across folds with confidence
       intervals, instead of being computed once on the whole dataset.
  5.3 / 6.3
       SHAP output is framed as an explanatory attribution of MODEL
       BEHAVIOUR, not as evidence of physical causality. Wording for the
       paper is printed at the end of the run.
  4.4  Figures are saved at 400 dpi with grayscale-readable styling.

This script replaces the two earlier SHAP scripts, which fitted a single
untuned RF on one 80/20 split and computed importance on the full dataset.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend: avoids Tkinter thread crashes when n_jobs=-1
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats

from config import (CFG, ACTIVE_SCENARIO, ALL_FEATURES, N_OUTER_SPLITS,
                    N_REPEATS, RANDOM_STATE, N_JOBS, OUTPUT_DIR)
from data_utils import load_dataset, ensure_outdir

ensure_outdir(OUTPUT_DIR)

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("[warn] shap not installed -> SHAP section skipped "
          "(pip install shap)")


def build_pipe():
    return ImbPipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
        ('clf', RandomForestClassifier(n_estimators=500,
                                       random_state=RANDOM_STATE,
                                       n_jobs=N_JOBS)),
    ])


if __name__ == '__main__':
    X, y, groups, audit = load_dataset(features=ALL_FEATURES)
    feature_names = list(X.columns)

    cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS,
                                 random_state=RANDOM_STATE)

    # ========================================================
    # 1. FOLD-WISE PERMUTATION IMPORTANCE  (comment 3.1)
    # ========================================================
    print(f"\n{'='*66}\nFOLD-WISE PERMUTATION IMPORTANCE - {CFG['label']}\n{'='*66}")
    per_fold = []
    rank_counts = {f: [] for f in feature_names}

    for fold_i, (tr, te) in enumerate(cv.split(X, y)):
        pipe = build_pipe()
        pipe.fit(X.iloc[tr], y.iloc[tr])            # train fold only

        pi = permutation_importance(pipe, X.iloc[te], y.iloc[te],
                                    n_repeats=15, random_state=RANDOM_STATE,
                                    n_jobs=N_JOBS, scoring='f1_macro')
        per_fold.append(pi.importances_mean)

        order = np.argsort(pi.importances_mean)[::-1]
        for rank, idx in enumerate(order):
            rank_counts[feature_names[idx]].append(rank + 1)

    per_fold = np.vstack(per_fold)

    rows = []
    for j, f in enumerate(feature_names):
        v = per_fold[:, j]
        h = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1) if len(v) > 1 else np.nan
        rows.append({
            'Feature': f,
            'Importance_mean': v.mean(),
            'Importance_SD': v.std(),
            'CI_low': v.mean() - h, 'CI_high': v.mean() + h,
            'Mean_rank': np.mean(rank_counts[f]),
            'Times_ranked_1st': int(np.sum(np.array(rank_counts[f]) == 1)),
            'n_folds': len(v),
        })
    imp = pd.DataFrame(rows).sort_values('Importance_mean', ascending=False)
    print(imp.to_string(index=False))

    p = os.path.join(OUTPUT_DIR, f"perm_importance_foldwise_{ACTIVE_SCENARIO}.csv")
    imp.to_csv(p, index=False)
    print(f"\n[saved] {p}")

    # ---- figure ----
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=400)
    order = imp.sort_values('Importance_mean')
    ax.barh(order['Feature'], order['Importance_mean'],
            xerr=order['Importance_SD'], capsize=4,
            color='0.75', edgecolor='black', linewidth=0.9)
    ax.set_xlabel('Permutation importance (macro-F1 drop)')
    ax.set_title(f"Fold-wise permutation importance - {CFG['label']}\n"
                 f"(mean ± SD over {per_fold.shape[0]} folds)", fontsize=10)
    ax.grid(axis='x', alpha=0.3, linestyle=':')
    fig.tight_layout()
    fp = os.path.join(OUTPUT_DIR, f"perm_importance_{ACTIVE_SCENARIO}.png")
    fig.savefig(fp, dpi=400, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {fp}")

    # ========================================================
    # 2. SHAP ON HELD-OUT FOLDS ONLY  (comments 5.3, 6.3)
    # ========================================================
    if SHAP_OK:
        print(f"\n{'='*66}\nSHAP (held-out folds, aggregated)\n{'='*66}")
        inner_cv = RepeatedStratifiedKFold(n_splits=N_OUTER_SPLITS, n_repeats=1,
                                           random_state=RANDOM_STATE)
        shap_chunks, x_chunks = [], []

        for tr, te in inner_cv.split(X, y):
            pipe = build_pipe()
            pipe.fit(X.iloc[tr], y.iloc[tr])

            scaler = pipe.named_steps['scaler']
            model = pipe.named_steps['clf']
            X_te_scaled = pd.DataFrame(scaler.transform(X.iloc[te]),
                                       columns=feature_names)

            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_te_scaled)
            if isinstance(sv, list):
                sv = sv[1]
            elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                sv = sv[:, :, 1]
            shap_chunks.append(sv)
            x_chunks.append(X_te_scaled)

        shap_all = np.vstack(shap_chunks)
        X_all_scaled = pd.concat(x_chunks, ignore_index=True)

        mean_abs = np.abs(shap_all).mean(axis=0)
        shap_df = pd.DataFrame({'Feature': feature_names,
                                'Mean_abs_SHAP': mean_abs}
                               ).sort_values('Mean_abs_SHAP', ascending=False)
        print(shap_df.to_string(index=False))
        p = os.path.join(OUTPUT_DIR, f"shap_importance_{ACTIVE_SCENARIO}.csv")
        shap_df.to_csv(p, index=False)
        print(f"[saved] {p}")

        plt.figure(figsize=(7.2, 4.4), dpi=400)
        shap.summary_plot(shap_all, X_all_scaled, show=False, plot_size=None)
        plt.title(f"SHAP summary (Class 1) - {CFG['label']}", fontsize=10)
        plt.tight_layout()
        sp = os.path.join(OUTPUT_DIR, f"shap_summary_{ACTIVE_SCENARIO}.png")
        plt.savefig(sp, dpi=400, bbox_inches='tight')
        plt.close()
        print(f"[saved] {sp}")

        plt.figure(figsize=(6.8, 4.0), dpi=400)
        shap.summary_plot(shap_all, X_all_scaled, plot_type='bar', show=False,
                          color='0.6', plot_size=None)
        plt.title(f"Mean |SHAP| - {CFG['label']}", fontsize=10)
        plt.tight_layout()
        bp = os.path.join(OUTPUT_DIR, f"shap_bar_{ACTIVE_SCENARIO}.png")
        plt.savefig(bp, dpi=400, bbox_inches='tight')
        plt.close()
        print(f"[saved] {bp}")

    # ========================================================
    # 3. WORDING REMINDER FOR THE PAPER
    # ========================================================
    print("\n" + "=" * 66)
    print("WORDING REMINDER (comments 5.3 / 6.3)")
    print("=" * 66)
    print("""
SHAP values attribute this model's predictions to input features. They
describe how the trained classifier uses the features, NOT a physical
causal mechanism in the power system. In the revised text, replace
phrasings such as "lower spectral radius drives larger cascades" with
"the model associates lower spectral radius with larger predicted cascade
size", and present the power-flow redistribution discussion as a plausible
physical interpretation consistent with the attributions rather than as a
demonstrated causal mechanism.
""")
    print("Done. Change ACTIVE_SCENARIO in config.py and re-run for the others.")