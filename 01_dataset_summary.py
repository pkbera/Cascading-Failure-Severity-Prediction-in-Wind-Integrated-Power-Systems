"""
01_dataset_summary.py
=====================
Addresses Reviewer comments:
  2.5 / 4.1  -> dataset size, discarded samples, class balance per scenario
  3.5        -> justification of the cascade-size threshold
  7.6        -> explicit accounting of trivial and collapse exclusions

Run this once per scenario (edit ACTIVE_SCENARIO in config.py).
Each run appends a row to results/dataset_summary.csv so that after all four
runs you have the complete table for the paper.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import CFG, ACTIVE_SCENARIO, COLLAPSE_MAX, TRIVIAL_MIN, OUTPUT_DIR
from data_utils import load_raw, load_dataset, assign_class, ensure_outdir

ensure_outdir(OUTPUT_DIR)

# ============================================================
# 1. DATASET AUDIT AT THE CHOSEN THRESHOLD
# ============================================================
X, y, groups, audit = load_dataset()

summary_path = os.path.join(OUTPUT_DIR, "dataset_summary.csv")
row = pd.DataFrame([audit])
if os.path.exists(summary_path):
    prev = pd.read_csv(summary_path)
    prev = prev[prev['scenario'] != audit['scenario']]        # replace old row
    row = pd.concat([prev, row], ignore_index=True)
row.to_csv(summary_path, index=False)
print(f"\n[saved] {summary_path}")

# ============================================================
# 2. THRESHOLD SWEEP  (justification, comment 3.5)
# ============================================================
raw = load_raw()
cs = raw['CascadeSizePerEvent'].dropna()
cs = cs[(cs >= TRIVIAL_MIN) & (cs <= COLLAPSE_MAX)]

print("\n=== Threshold sweep (Class 0 = [min,t], Class 1 = [t+1,max]) ===")
print(f"{'t':>4} {'Class0':>9} {'Class1':>9} {'Class1%':>9} {'|50-C1%|':>10}")

sweep_rows = []
for t in range(int(cs.min()), int(cs.max())):
    c0 = int((cs <= t).sum())
    c1 = int((cs > t).sum())
    if c0 == 0 or c1 == 0:
        continue
    pct = 100.0 * c1 / (c0 + c1)
    dist = abs(50.0 - pct)
    marker = "  <-- used in paper" if t == CFG['threshold'] else ""
    print(f"{t:>4} {c0:>9} {c1:>9} {pct:>8.1f}% {dist:>10.1f}{marker}")
    sweep_rows.append({'scenario': CFG['label'], 't': t, 'class0': c0,
                       'class1': c1, 'class1_pct': pct, 'dist_from_50': dist})

sweep = pd.DataFrame(sweep_rows)
best = sweep.loc[sweep['dist_from_50'].idxmin()]
print(f"\nMost balanced t = {int(best['t'])} ({best['class1_pct']:.1f}% Class 1)")
print(f"Threshold used  = {CFG['threshold']} "
      f"({sweep.loc[sweep['t'] == CFG['threshold'], 'class1_pct'].values[0]:.1f}% Class 1)")

sweep_path = os.path.join(OUTPUT_DIR, f"threshold_sweep_{ACTIVE_SCENARIO}.csv")
sweep.to_csv(sweep_path, index=False)
print(f"[saved] {sweep_path}")

# ============================================================
# 3. OTSU (reported for transparency, comment 3.5)
# ============================================================
def otsu_1d(values):
    values = np.asarray(values, dtype=float)
    vmin, vmax = values.min(), values.max()
    n_bins = int(vmax - vmin) + 1
    hist, edges = np.histogram(values, bins=n_bins, range=(vmin, vmax + 1))
    centers = 0.5 * (edges[:-1] + edges[1:])
    total, sum_total = hist.sum(), (hist * centers).sum()
    sum_bg = w_bg = 0.0
    best_var, best_t = -1.0, centers[0]
    for i in range(len(hist)):
        w_bg += hist[i]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += hist[i] * centers[i]
        var = w_bg * w_fg * ((sum_bg / w_bg) - ((sum_total - sum_bg) / w_fg)) ** 2
        if var > best_var:
            best_var, best_t = var, centers[i]
    return best_t

otsu_t = otsu_1d(cs.values)
print(f"\nOtsu threshold for this scenario: {otsu_t:.2f}")
print("(Report this honestly in the paper alongside the threshold actually used.)")

# ============================================================
# 4. HISTOGRAM FIGURE  (publication quality, comment 4.4)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=400)
edges = np.arange(cs.min(), cs.max() + 2) - 0.5
ax.hist(cs, bins=edges, color='0.65', edgecolor='black', linewidth=0.8)
ax.axvline(CFG['threshold'] + 0.5, color='black', linestyle='--', linewidth=2,
           label=f"Class boundary = {CFG['threshold']}")
ax.axvline(otsu_t, color='black', linestyle=':', linewidth=2,
           label=f"Otsu = {otsu_t:.1f}")
ax.set_xlabel('Cascade size (number of tripped lines)')
ax.set_ylabel('Number of events')
ax.set_title(f"Cascade size distribution - {CFG['label']}")
ax.legend(frameon=False)
ax.grid(axis='y', alpha=0.3, linestyle=':')
fig.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, f"hist_cascade_{ACTIVE_SCENARIO}.png")
fig.savefig(fig_path, dpi=400, bbox_inches='tight')
print(f"[saved] {fig_path}")
plt.close(fig)

print("\nDone. Re-run with a different ACTIVE_SCENARIO to build the full table.")
