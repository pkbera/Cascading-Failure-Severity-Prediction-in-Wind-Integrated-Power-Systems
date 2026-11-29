"""
config.py
=========
SINGLE PLACE TO EDIT when switching between scenario types.

Set ACTIVE_SCENARIO to one of: 'n1wind', 'n2wind', 'n1load', 'n2load'
Then run the numbered scripts in order.
"""

# ============================================================
# 1. WHICH SCENARIO ARE YOU RUNNING?
# ============================================================
ACTIVE_SCENARIO = 'n1wind'        # <-- EDIT THIS ONLY

# ============================================================
# 2. SCENARIO DEFINITIONS
# ============================================================
# DATA_ROOT points at the folder holding the four dataset directories
# (n1loadvariation, n2loadvariation, n1windvariation, n2windvariation).
# The default assumes the layout of this repository; override with the
# CASCADE_DATA_ROOT environment variable if the data live elsewhere.
import os
DATA_ROOT = os.environ.get(
    "CASCADE_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

# n_scenarios : 5 for wind PEM (2m+1, m=2), 41 for load PEM (2m+1, m=20)
# threshold   : Class 0 = [0, threshold], Class 1 = [threshold+1, COLLAPSE_MAX]
#
# NOTE ON THRESHOLDS: the class boundary is 4 in every scenario, matching
# Table 1 of the manuscript: Class 0 is a cascade of 4 or fewer tripped
# lines, Class 1 is more than 4.

SCENARIOS = {
    'n1wind': {
        'base_path':    os.path.join(DATA_ROOT, "n1windvariation"),
        'centrality':   "Scenario{i}_Centrality_wind_n1.xlsx",
        'spectral':     "Scenario{i}_Spectral_wind_n1.xlsx",
        'cascade':      "Scenario{i}_CascadeSize_wind_n1.xlsx",
        'n_scenarios':  5,
        'threshold':    4,
        'label':        'N-1 Wind',
    },
    'n2wind': {
        'base_path':    os.path.join(DATA_ROOT, "n2windvariation"),
        'centrality':   "Scenario{i}_Centrality.xlsx",
        'spectral':     "Scenario{i}_Spectral.xlsx",
        'cascade':      "Scenario{i}_CascadeSize.xlsx",
        'n_scenarios':  5,
        'threshold':    4,
        'label':        'N-2 Wind',
    },
    'n1load': {
        'base_path':    os.path.join(DATA_ROOT, "n1loadvariation"),
        'centrality':   "Scenario{i}_Centrality_load_n1.xlsx",
        'spectral':     "Scenario{i}_Spectral_load_n1.xlsx",
        'cascade':      "Scenario{i}_CascadeSize_load_n1.xlsx",
        'n_scenarios':  41,
        'threshold':    4,
        'label':        'N-1 Load',
    },
    'n2load': {
        'base_path':    os.path.join(DATA_ROOT, "n2loadvariation"),
        'centrality':   "Scenario{i}_Centrality_load_n2.xlsx",
        'spectral':     "Scenario{i}_Spectral_load_n2.xlsx",
        'cascade':      "Scenario{i}_CascadeSize_load_n2.xlsx",
        'n_scenarios':  41,
        'threshold':    4,
        'label':        'N-2 Load',
    },
}

CFG = SCENARIOS[ACTIVE_SCENARIO]

# ============================================================
# 3. LABEL DEFINITION
# ============================================================
COLLAPSE_MAX = 15      # cascade sizes > COLLAPSE_MAX are discarded (collapse)
TRIVIAL_MIN  = 0       # cascade sizes < TRIVIAL_MIN are discarded (trivial)
                       # set to 1 if you want to discard size-0 events

# ============================================================
# 4. FEATURE SETS  (for ablation, Reviewer comment 4.2)
# ============================================================
CENTRALITY_FEATURES = ['closeAvg_post', 'degAvg_post', 'degMax_post']
SPECTRAL_FEATURES   = ['SpecR_Post', 'NatC_Post']
ALL_FEATURES        = CENTRALITY_FEATURES + SPECTRAL_FEATURES

# Feature sets compared in the ablation study
FEATURE_SETS = {
    'Spectral only (2F)':        SPECTRAL_FEATURES,
    'Centrality only (3F)':      CENTRALITY_FEATURES,
    'Top-3 (3F)':                ['SpecR_Post', 'NatC_Post', 'closeAvg_post'],
    'Top-4 (4F)':                ['SpecR_Post', 'NatC_Post', 'closeAvg_post', 'degMax_post'],
    'All (5F)':                  ALL_FEATURES,
}

# ============================================================
# 5. CROSS-VALIDATION SETTINGS
# ============================================================
N_OUTER_SPLITS = 5
N_REPEATS      = 5        # repeated CV -> 25 fold scores per model (comment 3.4)
N_INNER_SPLITS = 3
N_ITER_SEARCH  = 40       # RandomizedSearchCV iterations (reduce if slow)
RANDOM_STATE   = 42
N_JOBS         = -1

# Grouping variable for group-wise CV (comment 3.3)
#   'event'    -> same contingency across all PEM scenarios kept together
#   'scenario' -> same operating scenario kept together
GROUP_BY = 'event'

OUTPUT_DIR = "results"
