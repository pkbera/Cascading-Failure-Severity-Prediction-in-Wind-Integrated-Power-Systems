"""
data_utils.py
=============
Shared data loading for all analysis scripts.

KEY FIXES vs. the original pipeline:
  * Merges centrality / spectral / cascade tables ON THE 'Event' COLUMN
    instead of concatenating by row position. The original code concatenated
    positionally, which silently misaligns features and labels whenever a
    scenario file is missing rows (e.g. a non-converged power flow).
  * Retains Event ID and Scenario ID so that group-wise cross-validation
    can keep correlated samples together (Reviewer comments 3.3, 5.4, 7.4).
  * Tracks every discarded sample and why (Reviewer comments 2.5, 4.1, 7.6).
"""
import os
import numpy as np
import pandas as pd

from config import CFG, COLLAPSE_MAX, TRIVIAL_MIN, ALL_FEATURES


def _read_one_scenario(i):
    """Load and merge the three tables for scenario i."""
    bp = CFG['base_path']
    f_cent = os.path.join(bp, CFG['centrality'].format(i=i))
    f_spec = os.path.join(bp, CFG['spectral'].format(i=i))
    f_casc = os.path.join(bp, CFG['cascade'].format(i=i))

    cent = pd.read_excel(f_cent)
    spec = pd.read_excel(f_spec)
    casc = pd.read_excel(f_casc)

    # ---- merge on Event, not on row position ----
    df = cent.merge(spec, on='Event', how='outer', suffixes=('', '_spec'))
    df = df.merge(casc, on='Event', how='outer', suffixes=('', '_casc'))
    df['Scenario'] = i
    return df


def load_raw():
    """Load all scenarios, merged, with no filtering applied yet."""
    frames = []
    missing = []
    for i in range(1, CFG['n_scenarios'] + 1):
        try:
            frames.append(_read_one_scenario(i))
        except FileNotFoundError:
            missing.append(i)
    if missing:
        print(f"[warn] missing scenario files: {missing}")
    if not frames:
        raise FileNotFoundError(f"No scenario files found under {CFG['base_path']}")
    return pd.concat(frames, ignore_index=True)


def assign_class(x, threshold):
    """Class 0 = [TRIVIAL_MIN, threshold]; Class 1 = [threshold+1, COLLAPSE_MAX]."""
    if pd.isna(x):
        return np.nan
    if x < TRIVIAL_MIN:
        return np.nan                    # trivial, discarded
    if x > COLLAPSE_MAX:
        return np.nan                    # collapse, discarded
    return 0 if x <= threshold else 1


def load_dataset(threshold=None, features=None, verbose=True):
    """
    Returns
    -------
    X        : DataFrame of features
    y        : Series of binary labels
    groups   : DataFrame with 'Event' and 'Scenario' columns (for group CV)
    audit    : dict of sample accounting numbers (for the dataset table)
    """
    threshold = CFG['threshold'] if threshold is None else threshold
    features = ALL_FEATURES if features is None else features

    raw = load_raw()
    n_raw = len(raw)

    # ---- accounting: feature NaNs (non-converged post-contingency PF) ----
    feat_nan_mask = raw[features].isna().any(axis=1)
    n_feat_nan = int(feat_nan_mask.sum())

    # ---- accounting: label NaNs ----
    label_nan_mask = raw['CascadeSizePerEvent'].isna()
    n_label_nan = int(label_nan_mask.sum())

    # ---- accounting: trivial / collapse exclusions ----
    cs = raw['CascadeSizePerEvent']
    n_trivial = int((cs < TRIVIAL_MIN).sum())
    n_collapse = int((cs > COLLAPSE_MAX).sum())

    # ---- apply filtering ----
    df = raw.copy()
    df['target'] = df['CascadeSizePerEvent'].apply(lambda v: assign_class(v, threshold))
    df = df.dropna(subset=features + ['target'])

    X = df[features].reset_index(drop=True)
    y = df['target'].astype(int).reset_index(drop=True)
    groups = df[['Event', 'Scenario']].reset_index(drop=True)

    # ---- how does dropout split by class? (comment 2.5) ----
    valid_label = raw['CascadeSizePerEvent'].apply(lambda v: assign_class(v, threshold))
    dropped_by_feature = raw[feat_nan_mask & valid_label.notna()]
    drop_c0 = int((dropped_by_feature['CascadeSizePerEvent'] <= threshold).sum())
    drop_c1 = int((dropped_by_feature['CascadeSizePerEvent'] > threshold).sum())

    audit = {
        'scenario':              CFG['label'],
        'threshold':             threshold,
        'raw_rows':              n_raw,
        'discarded_feature_nan': n_feat_nan,
        'discarded_label_nan':   n_label_nan,
        'discarded_trivial':     n_trivial,
        'discarded_collapse':    n_collapse,
        'final_n':               len(X),
        'class0':                int((y == 0).sum()),
        'class1':                int((y == 1).sum()),
        'class1_pct':            100.0 * (y == 1).mean() if len(y) else np.nan,
        'featnan_dropped_class0': drop_c0,
        'featnan_dropped_class1': drop_c1,
        'n_unique_events':       int(groups['Event'].nunique()),
        'n_unique_scenarios':    int(groups['Scenario'].nunique()),
    }

    if verbose:
        print(f"\n=== Dataset: {CFG['label']} (threshold = {threshold}) ===")
        print(f"Raw rows loaded            : {n_raw}")
        print(f"Discarded (feature NaN)    : {n_feat_nan}")
        print(f"Discarded (label NaN)      : {n_label_nan}")
        print(f"Discarded (trivial <{TRIVIAL_MIN}) : {n_trivial}")
        print(f"Discarded (collapse >{COLLAPSE_MAX}): {n_collapse}")
        print(f"Final usable samples       : {len(X)}")
        print(f"Class 0 / Class 1          : {audit['class0']} / {audit['class1']}"
              f"  ({audit['class1_pct']:.1f}% Class 1)")
        print(f"Feature-NaN dropout by class: C0={drop_c0}, C1={drop_c1}"
              f"   <-- check this is not class-dependent")
        print(f"Unique contingency events  : {audit['n_unique_events']}")

    return X, y, groups, audit


def get_group_vector(groups, group_by):
    """Return the grouping vector for group-wise CV."""
    if group_by == 'event':
        return groups['Event'].values
    elif group_by == 'scenario':
        return groups['Scenario'].values
    raise ValueError("group_by must be 'event' or 'scenario'")


def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)
    return path
