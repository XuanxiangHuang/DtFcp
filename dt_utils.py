"""
dt_utils.py

Shared utilities for fitted scikit-learn DecisionTreeClassifier objects.

This module is encoding-independent: both enc_tree_mc.py and enc_dsets_mc.py
can use these helpers.

NOTE: Each opposite-label disagreement set is a weak contrastive explanation
(WCXp). After removing duplicates and strict supersets, the remaining sets
are exactly all contrastive explanations (CXps) for the given instance.
"""

from __future__ import annotations

from typing import Iterable, Sequence
from sklearn.tree import DecisionTreeClassifier

import numpy as np


__all__ = [
    "is_leaf",
    "leaf_label",
    "branch_matches_instance",
    "get_tested_features",
    "validate_inputs",
    "is_trivial_constant_case",
    "iter_leaf_paths",
    "disagreement_set_for_path",
    "opposite_leaf_disagreement_sets",
    "all_cxps",
]


def is_leaf(
    tree,
    node: int,
) -> bool:
    """Return True iff node is a leaf in a sklearn decision tree."""
    return tree.children_left[node] == tree.children_right[node]


def leaf_label(
    clf: DecisionTreeClassifier,
    node: int,
) -> object:
    """Return the predicted class label at a leaf node."""
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    class_pos = int(np.argmax(clf.tree_.value[node][0]))
    return clf.classes_[class_pos]


def branch_matches_instance(
    x_value: float,
    threshold: float,
    is_left: bool,
) -> bool:
    """Return whether an instance value follows the given sklearn tree branch.

    For sklearn decision trees, the left branch means x_j <= threshold and the
    right branch means x_j > threshold.
    """
    return bool(x_value <= threshold) if is_left else bool(x_value > threshold)


def get_tested_features(clf: DecisionTreeClassifier) -> list[int]:
    """Return original 0-based feature indices actually tested by the tree."""
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    return sorted(int(j) for j in np.unique(clf.tree_.feature) if int(j) >= 0)


def validate_inputs(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
    target_feature: int,
) -> tuple[np.ndarray, int]:
    """Validate a criticality query and return the flattened instance and n_features."""
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    x_arr = np.asarray(x).ravel()
    n_features = int(getattr(clf, "n_features_in_", x_arr.shape[0]))

    if x_arr.shape[0] != n_features:
        raise ValueError(f"x has length {x_arr.shape[0]}, but clf expects {n_features} features.")
    if not 0 <= target_feature < n_features:
        raise ValueError(f"target_feature must be in [0, {n_features - 1}].")

    return x_arr, n_features


def is_trivial_constant_case(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
) -> bool:
    """Return True iff there is no opposite-class leaf for the prediction on x."""
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    x_arr = np.asarray(x).ravel()
    tree = clf.tree_
    target_class = clf.predict(x_arr.reshape(1, -1))[0]

    for node in range(tree.node_count):
        if is_leaf(tree, node) and leaf_label(clf, node) != target_class:
            return False

    return True


def iter_leaf_paths(clf: DecisionTreeClassifier):
    """Yield (leaf_node, path) for every leaf of a fitted sklearn tree.

    Each path is a tuple of triples (feature, threshold, is_left), from root
    to that leaf.

    For sklearn trees:
      - is_left=True  means the branch x_feature <= threshold;
      - is_left=False means the branch x_feature > threshold.
    """
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    tree = clf.tree_
    stack = [(0, tuple())]

    while stack:
        node, path = stack.pop()

        if is_leaf(tree, node):
            yield node, path
            continue

        feature = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])

        # Push right first so the traversal is deterministic left-to-right DFS.
        stack.append((right, path + ((feature, threshold, False),)))
        stack.append((left, path + ((feature, threshold, True),)))


def disagreement_set_for_path(
    x: Sequence[float],
    path: Iterable[tuple[int, float, bool]],
) -> frozenset[int]:
    """Return the disagreement set induced by a root-to-leaf path.

    For an opposite-label leaf ell, this computes

        D_ell(v) = {j : v_j is not in the path-feasibility region of X_j at ell}.

    In a sklearn threshold tree, feature j belongs to D_ell(v) iff v_j violates
    at least one branch constraint on the path. This also handles repeated tests
    of the same feature along a path.
    """
    x_arr = np.asarray(x).ravel()
    dset: set[int] = set()

    for feature, threshold, is_left in path:
        feature = int(feature)

        if not 0 <= feature < x_arr.shape[0]:
            raise ValueError(
                f"path contains feature index {feature}, but x has length {x_arr.shape[0]}."
            )

        if not branch_matches_instance(
            float(x_arr[feature]),
            float(threshold),
            bool(is_left),
        ):
            dset.add(feature)

    return frozenset(dset)


def opposite_leaf_disagreement_sets(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
) -> list[frozenset[int]]:
    """Return one disagreement set D_l(v) for each opposite-label leaf.

    This function does not reduce the family. In particular, duplicates and
    supersets are kept.
    """
    if not hasattr(clf, "tree_"):
        raise TypeError("clf must be a fitted sklearn DecisionTreeClassifier.")

    x_arr = np.asarray(x).ravel()
    n_features = int(getattr(clf, "n_features_in_", x_arr.shape[0]))

    if x_arr.shape[0] != n_features:
        raise ValueError(f"x has length {x_arr.shape[0]}, but clf expects {n_features} features.")

    target_class = clf.predict(x_arr.reshape(1, -1))[0]

    dsets: list[frozenset[int]] = []
    for leaf, path in iter_leaf_paths(clf):
        if leaf_label(clf, leaf) != target_class:
            dsets.append(disagreement_set_for_path(x_arr, path))

    return dsets


def all_cxps(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
) -> list[frozenset[int]]:
    """Return all CXps for the prediction of a fitted sklearn tree on x.

    Collect the opposite-label disagreement sets, remove duplicates, and
    discard every strict superset of another set. Each disagreement set is
    a WCXp, and every WCXp contains a disagreement set: an input witnessing
    a different prediction reaches an opposite-label leaf and must change
    every feature in that leaf's disagreement set. Thus the subset-minimal
    disagreement sets are exactly the CXps.

    As in the experiment encodings, features vary independently over their
    domains. Returned sets use original 0-based feature indices, ordered
    first by size and then lexicographically. Binary and multiclass trees
    are supported. Return [] if no leaf has a different predicted label.
    """
    candidates = sorted(
        set(opposite_leaf_disagreement_sets(clf, x)),
        key=lambda dset: (len(dset), tuple(sorted(dset))),
    )
    cxps: list[frozenset[int]] = []
    for candidate in candidates:
        # Smaller sets come first, so retained sets never need to be removed.
        if not any(cxp.issubset(candidate) for cxp in cxps):
            cxps.append(candidate)
    return cxps
