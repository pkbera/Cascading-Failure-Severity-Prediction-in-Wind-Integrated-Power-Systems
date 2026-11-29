"""
05_aggregate_results.py
=======================
Run this LAST, after 01-04 have been run for all four scenarios
(n1wind, n2wind, n1load, n2load).

It collects every per-scenario CSV in results/ and assembles:
  * Table: dataset size / discarded samples / class balance   (comment 4.1)
  * Tables 1-4 replacement with 95% CIs                        (comment 3.4)
  * Combined significance summary                              (comment 3.7)
  * Combined ablation table                                    (comment 4.2)
  * Runtime/scalability table                                  (comment 4.6)
  * Fig. 6 replacement: grayscale-safe F1 comparison           (comment 4.4)

Nothing here re-trains anything; it only reads what 01-04 wrote.
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import OUTPUT_DIR
from data_utils import ensure_outdir

ensure_outdir(OUTPUT_DIR)
AGG = ensure_outdir(os.path.join(OUTPUT_DIR, "paper_tables"))


def _collect(pattern):
    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, pattern)))
    if not files:
        print(f"[warn] nothing matched {pattern}")
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# ============================================================
# 1. DATASET SUMMARY TABLE  (comment 4.1)
# ============================================================
ds_path = os.path.join(OUTPUT_DIR, "dataset_summary.csv")
if os.path.exists(ds_path):
    ds = pd.read_csv(ds_path)
    cols = ['scenario', 'threshold', 'raw_rows', 'discarded_feature_nan',
            'discarded_trivial', 'discarded_collapse', 'final_n',
            'class0', 'class1', 'class1_pct']
    ds_out = ds[[c for c in cols if c in ds.columns]].copy()
    ds_out.columns = ['Scenario', 'Boundary', 'Raw events', 'Discarded (PF fail)',
                      'Discarded (trivial)', 'Discarded (collapse)',
                      'Final N', 'Class 0', 'Class 1', 'Class 1 (%)']
    ds_out['Class 1 (%)'] = ds_out['Class 1 (%)'].round(1)
    p = os.path.join(AGG, "table_dataset_summary.csv")
    ds_out.to_csv(p, index=False)
    print("\n=== DATASET SUMMARY (paste into paper) ===")
    print(ds_out.to_string(index=False))
    print(f"[saved] {p}")

# ============================================================
# 2. MAIN PERFORMANCE TABLES WITH CIs  (comments 3.4, 4.3)
# ============================================================
bench = _collect("benchmark_*.csv")
if len(bench):
    bench['Acc (95% CI)'] = bench.apply(
        lambda r: f"{r['Accuracy']:.2f} [{r['Acc_CI_low']:.2f}, {r['Acc_CI_high']:.2f}]",
        axis=1)
    bench['F1 (95% CI)'] = bench.apply(
        lambda r: f"{r['F1_macro']:.3f} [{r['F1_CI_low']:.3f}, {r['F1_CI_high']:.3f}]",
        axis=1)
    bench['AUC (95% CI)'] = bench.apply(
        lambda r: f"{r['AUC']:.3f} [{r['AUC_CI_low']:.3f}, {r['AUC_CI_high']:.3f}]",
        axis=1)

    main_cols = ['Scenario', 'CV', 'Features', 'Model',
                 'Acc (95% CI)', 'F1 (95% CI)', 'AUC (95% CI)',
                 'Prec_C0', 'Recall_C0', 'Prec_C1', 'Recall_C1']
    tbl = bench[[c for c in main_cols if c in bench.columns]].copy()
    for c in ['Prec_C0', 'Recall_C0', 'Prec_C1', 'Recall_C1']:
        if c in tbl:
            tbl[c] = tbl[c].round(3)
    p = os.path.join(AGG, "table_performance_full.csv")
    tbl.to_csv(p, index=False)
    print(f"\n[saved] {p}")

    # one table per scenario x CV type, mirroring Tables 1-4
    for (scen, cvname), grp in bench.groupby(['Scenario', 'CV']):
        piv = grp.pivot_table(index='Model', columns='Features',
                              values=['Accuracy', 'F1_macro', 'AUC'])
        safe = f"{scen}_{cvname}".replace(' ', '_').replace('(', '').replace(')', '')
        piv.round(4).to_csv(os.path.join(AGG, f"table_{safe}.csv"))
    print(f"[saved] per-scenario tables in {AGG}")

    # ---- runtime table (comment 4.6) ----
    if 'FitTime_s' in bench.columns:
        rt = (bench.groupby(['Scenario', 'Model'])
              [['FitTime_s', 'PredTime_ms_per_sample']].mean().reset_index())
        rt.columns = ['Scenario', 'Model', 'Mean fit time (s)',
                      'Inference (ms/sample)']
        rt = rt.round({'Mean fit time (s)': 2, 'Inference (ms/sample)': 4})
        p = os.path.join(AGG, "table_runtime.csv")
        rt.to_csv(p, index=False)
        print("\n=== RUNTIME (comment 4.6) ===")
        print(rt.to_string(index=False))
        print(f"[saved] {p}")

# ============================================================
# 3. SIGNIFICANCE SUMMARY  (comment 3.7)
# ============================================================
sig = _collect("significance_*.csv")
if len(sig):
    p = os.path.join(AGG, "table_significance_full.csv")
    sig.to_csv(p, index=False)
    if 'Significant_0.05' in sig.columns:
        n_sig = int(sig['Significant_0.05'].sum())
        print(f"\n=== SIGNIFICANCE ===")
        print(f"{n_sig} of {len(sig)} model pairs differ significantly "
              f"(Holm-corrected, alpha=0.05).")
        print("Pairs that are NOT significant should not be described as "
              "one model 'outperforming' another in the text.")
    print(f"[saved] {p}")

# ============================================================
# 4. ABLATION + BASELINES  (comments 4.2, 3.6)
# ============================================================
abl = _collect("ablation_*.csv")
if len(abl):
    keep = ['Scenario', 'Configuration', 'n_features', 'Accuracy', 'F1_macro',
            'F1_CI_low', 'F1_CI_high', 'AUC']
    out = abl[[c for c in keep if c in abl.columns]].round(4)
    p = os.path.join(AGG, "table_ablation.csv")
    out.to_csv(p, index=False)
    print("\n=== ABLATION ===")
    print(out.to_string(index=False))
    print(f"[saved] {p}")

base = _collect("baselines_*.csv")
if len(base):
    keep = ['Scenario', 'Configuration', 'Accuracy', 'F1_macro', 'AUC']
    out = base[[c for c in keep if c in base.columns]].round(4)
    p = os.path.join(AGG, "table_baselines.csv")
    out.to_csv(p, index=False)
    print("\n=== BASELINES ===")
    print(out.to_string(index=False))
    print(f"[saved] {p}")

aug = _collect("augmentation_test_*.csv")
if len(aug):
    p = os.path.join(AGG, "table_augmentation.csv")
    aug.round(4).to_csv(p, index=False)
    print("\n=== FEATURE AUGMENTATION 3F -> 4F ===")
    print(aug.round(4).to_string(index=False))
    print(f"[saved] {p}")
    print("\nOnly claim augmentation 'helps' where Verdict says significant.")

# ============================================================
# 5. FIG. 6 REPLACEMENT (grayscale-safe, comment 4.4)
# ============================================================
if len(bench):
    strat = bench[bench['CV'] == 'RepeatedStratified']
    if len(strat):
        scen_order = [s for s in ['N-1 Load', 'N-1 Wind', 'N-2 Load', 'N-2 Wind']
                      if s in strat['Scenario'].unique()]
        models = sorted(strat['Model'].unique())
        n_panels = len(scen_order)
        if n_panels:
            ncol = 2
            nrow = int(np.ceil(n_panels / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.6 * nrow),
                                     dpi=400, sharey=True)
            axes = np.atleast_1d(axes).ravel()
            width = 0.38
            for ax, scen in zip(axes, scen_order):
                sub = strat[strat['Scenario'] == scen]
                xs = np.arange(len(models))
                for offset, (feat, hatch, shade) in zip(
                        (-width / 2, width / 2),
                        [(3, '//', '0.80'), (4, 'xx', '0.55')]):
                    vals, errs = [], []
                    for m in models:
                        r = sub[(sub['Model'] == m) & (sub['Features'] == feat)]
                        vals.append(r['F1_macro'].values[0] if len(r) else np.nan)
                        errs.append(r['F1_SD'].values[0] if len(r) else np.nan)
                    ax.bar(xs + offset, vals, width, yerr=errs, capsize=3,
                           color=shade, edgecolor='black', linewidth=0.8,
                           hatch=hatch, label=f'{feat}F')
                ax.set_xticks(xs)
                ax.set_xticklabels(models, fontsize=8, rotation=15)
                ax.set_title(scen, fontsize=10)
                ax.set_ylim(0.4, 1.0)
                ax.grid(axis='y', alpha=0.3, linestyle=':')
            for ax in axes[n_panels:]:
                ax.axis('off')
            axes[0].set_ylabel('Macro F1-score')
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=2,
                       frameon=False, fontsize=9)
            fig.suptitle('Macro F1 by model, 3F vs 4F (mean ± SD over repeated CV)',
                         fontsize=11)
            fig.tight_layout(rect=[0, 0.05, 1, 0.97])
            fp = os.path.join(AGG, "fig_f1_comparison.png")
            fig.savefig(fp, dpi=400, bbox_inches='tight')
            plt.close(fig)
            print(f"\n[saved] {fp}")

print(f"\nAll paper-ready tables and figures are in: {AGG}")
