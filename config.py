"""
config.py

Global configuration for feature-criticality experiments on scikit-learn trees.

This module defines dataset selections, hyper-parameters for model training, 
and experimental settings for model-counting via GANAK.
"""

from pathlib import Path


# ---------------------------------------------------------------------
# Dataset selection
# ---------------------------------------------------------------------

# Small datasets for debugging.
DEBUG_DATASETS = [
    "iris",
    "corral",
    "nursery",
    ]

# Candidate non-image PMLB classification datasets with 30--200 input features.
DATASETS = [
    "chess",
    "soybean",
    "ionosphere",
    "dermatology",
    "backache",
    "calendarDOW",
    "tokyo1",
    "flags",
    "connect_4",
    "kddcup",
    "waveform_40",
    "spambase",
    "molecular_biology_promoters",
    "splice",
    "sonar",
    "analcatdata_authorship",
    "coil2000",
    "movement_libras",
    "clean2",
    "clean1",
    "dna",
]


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

RANDOM_STATE = 10
TEST_SIZE = 0.2
N_QUERIES = 30
MAX_FEATURES_PER_QUERY = 15


# ---------------------------------------------------------------------
# Decision tree training
# ---------------------------------------------------------------------

DT_PARAMS = {
    "max_depth": 15,
    "random_state": RANDOM_STATE,
}


# ---------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------
# Timeout for computing one score for one instance-feature pair.
TIMEOUT_SECONDS = 120


# ---------------------------------------------------------------------
# File names
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"
GANAK_BIN = ROOT_DIR / "tools" / "ganak"
LOCAL_PMLB_DIR = ROOT_DIR / "local_pmlb_data"

MODEL_TEMPLATE = "{dataset}_dt.joblib"

TREE_STATS_CSV = RESULT_DIR / "tree_stats.csv"
DEBUG_TREE_STATS_CSV = RESULT_DIR / "debug_tree_stats.csv"
RAW_RESULTS_CSV = RESULT_DIR / "raw_results.csv"
SUMMARY_CSV = RESULT_DIR / "summary_results.csv"
