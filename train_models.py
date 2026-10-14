"""
train_models.py

Training script for scikit-learn DecisionTreeClassifiers across multiple datasets.
This script saves the fitted models as joblib files and logs tree structural 
statistics (depth, nodes, tested features) to CSV files.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from config import (
    DATASETS,
    DEBUG_DATASETS,
    DT_PARAMS,
    MODEL_DIR,
    MODEL_TEMPLATE,
    RESULT_DIR,
    TREE_STATS_CSV,
    DEBUG_TREE_STATS_CSV,
    RANDOM_STATE,
)
from data_utils import prepare_dataset, seed_everything


USE_DEBUG = True  # Set to True to run only on DEBUG_DATASETS.


def get_tree_stats(clf: DecisionTreeClassifier) -> dict[str, int]:
    """Extract basic statistics from a trained sklearn decision tree."""
    tree = clf.tree_

    tested_features = sorted(
        int(j) for j in np.unique(tree.feature) if j >= 0
    )

    return {
        "actual_depth": int(clf.get_depth()),
        "num_leaves": int(clf.get_n_leaves()),
        "num_nodes": int(tree.node_count),
        "num_distinct_tested_features": len(tested_features),
    }


def train_one_dataset(dataset_name: str) -> tuple[DecisionTreeClassifier, dict[str, Any]]:
    """Train one decision tree and return the model and statistics."""
    data = prepare_dataset(dataset_name)

    X = data["X"]
    y = data["y"]
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    clf = DecisionTreeClassifier(**DT_PARAMS)
    clf.fit(X_train, y_train)

    y_train_pred = clf.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)

    y_test_pred = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    stats = {
        "dataset": dataset_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        **get_tree_stats(clf),
    }

    return clf, stats


def main() -> None:
    seed_everything(RANDOM_STATE)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = DEBUG_DATASETS if USE_DEBUG else DATASETS
    stats_rows = []

    for dataset_name in datasets:
        print(f"Training DT on {dataset_name}...")

        clf, stats = train_one_dataset(dataset_name)

        model_path = MODEL_DIR / MODEL_TEMPLATE.format(dataset=dataset_name)
        joblib.dump(clf, model_path)

        stats_rows.append(stats)

    tree_stats = pd.DataFrame(stats_rows)

    stats_csv = DEBUG_TREE_STATS_CSV if USE_DEBUG else TREE_STATS_CSV

    write_header = not stats_csv.exists()
    tree_stats.to_csv(stats_csv, mode="a", header=write_header, index=False)

    print(f"Saved models to {MODEL_DIR}")
    print(f"Saved tree statistics to {stats_csv}")


if __name__ == "__main__":
    main()
