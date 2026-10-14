"""
data_utils.py

Data loading and preprocessing utilities for feature-criticality experiments.

This module handles PMLB dataset retrieval, reproducible train/test splitting, 
and random seed management across NumPy, Python, and the environment.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
from pmlb import fetch_data
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TEST_SIZE, N_QUERIES, LOCAL_PMLB_DIR


def seed_everything(seed: int = RANDOM_STATE) -> None:
    """Fix common Python random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_dataset(dataset_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one PMLB dataset."""
    X, y = fetch_data(dataset_name, return_X_y=True, local_cache_dir=str(LOCAL_PMLB_DIR))
    return np.asarray(X), np.asarray(y)


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> list[np.ndarray]:
    """Split data into train/test sets with fixed random seed."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def sample_test_queries(
    X_test: np.ndarray,
    n_queries: int = N_QUERIES,
    random_state: int = RANDOM_STATE
) -> np.ndarray:
    """Sample test instances as explanation queries."""
    rng = np.random.default_rng(random_state)
    n = len(X_test)
    size = min(n_queries, n)
    return rng.choice(n, size=size, replace=False)


def prepare_dataset(dataset_name: str) -> dict[str, Any]:
    """Load and split one dataset into a standard dictionary format."""
    X, y = load_dataset(dataset_name)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    return {
        "name": dataset_name,
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
