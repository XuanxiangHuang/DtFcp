"""
enc_tree_mc.py

Explicit Tree Encoding (ENC1) + model counting for feature criticality
in scikit-learn decision trees.
Can try different cardinality encoding: totalizer (our default choice), mtotalizer, kmtotalizer.

Conventions
-----------
- scikit-learn feature indices are 0-based: 0, ..., n_features - 1.
- The paper notation X_1, ..., X_n corresponds to Python indices 0, ..., n-1.
- SAT variables are allocated by PySAT's IDPool and are positive integers.
- Selector variables are allocated only for features that are actually tested
  by the fitted sklearn tree. Their names still use the original feature
  indices, i.e., ("P", feature_idx).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from pathlib import Path
import time
from typing import Optional, Sequence

import numpy as np
from pysat.card import CardEnc, EncType
from pysat.formula import CNF, IDPool
from pysat.solvers import Solver

from dt_utils import (
    is_leaf,
    leaf_label,
    branch_matches_instance,
    get_tested_features,
    validate_inputs,
    is_trivial_constant_case,
)

from mc_utils import CriticalityCNF, do_model_counting


__all__ = [
    "TreeEncoding",
    "compute_cpU_enc_tree",
    "compute_cpS_enc_tree",
]


@dataclass(frozen=True)
class TreeEncoding:
    """Explicit tree encoding for Crit(i,S;E)."""

    crit_cnf: CriticalityCNF
    target_feature: int
    target_class: object
    tested_features: list[int]
    opposite_leaves: list[int]

    def stats(self) -> dict:
        return {
            "num_vars": self.crit_cnf.n_vars,
            "num_clauses": self.crit_cnf.n_clauses,
            "num_opposite_leaves": len(self.opposite_leaves),
        }


def _is_unsat(crit_cnf: CriticalityCNF) -> bool:
    # We observed that GANAK may crash on UNSAT formulas, so we check satisfiability first.
    with Solver(bootstrap_with=crit_cnf.cnf.clauses) as solver:
        return not solver.solve()


# ---------------------------------------------------------------------------
# Variable allocation
# ---------------------------------------------------------------------------


def _selector(
    vpool: IDPool,
    feature: int,
) -> int:
    """Selector variable P_feature. The feature index is the original 0-based index."""
    return vpool.id(("P", feature))


def _active(
    vpool: IDPool,
    copy_id: int,
    node: int,
) -> int:
    """Activation variable r^{copy_id}_node."""
    return vpool.id(("r", copy_id, node))


def _waxp(
    vpool: IDPool,
    copy_id: int,
) -> int:
    """Indicator variable d^{copy_id}."""
    return vpool.id(("d", copy_id))


# ---------------------------------------------------------------------------
# Small CNF gadgets
# ---------------------------------------------------------------------------


def _add_iff(
    cnf: CNF,
    p: int,
    q: int,
) -> None:
    """Add p <-> q."""
    cnf.append([-p, q])       # p -> q
    cnf.append([p, -q])       # q -> p


def _add_iff_and_not(
    cnf: CNF,
    q: int,
    p: int,
    s: int,
) -> None:
    """Add q <-> (p and not s)."""
    cnf.append([-q, p])       # q -> p
    cnf.append([-q, -s])      # q -> not s
    cnf.append([-p, s, q])    # p and not s -> q


def _add_waxp_definition(
    cnf: CNF,
    d: int,
    opposite_acts: Sequence[int],
) -> None:
    """Add d <-> AND_{opposite leaves ell} not r_ell."""
    assert opposite_acts

    for r in opposite_acts:
        cnf.append([-d, -r])
    cnf.append([d, *opposite_acts])


# ---------------------------------------------------------------------------
# Internal encoding
# ---------------------------------------------------------------------------


def _build_tree_encoding(
    clf,
    x: Sequence[float],
    target_feature: int,
    *,
    cardinality: Optional[int] = None,
    card_encoding: int = EncType.totalizer,
) -> TreeEncoding:
    """
    Build Phi_i for Crit(i, S; E).

    Internal helper. Use compute_cpU_enc_tree or compute_cpS_enc_tree
    for ordinary use, since they handle the trivial constant and untested-target
    cases directly.

    Parameters
    ----------
    clf:
        Fitted sklearn DecisionTreeClassifier.
    x:
        Instance v to explain.
    target_feature:
        Original 0-based feature index i.
    cardinality:
        Optional exact constraint |S| = cardinality, where S ranges only over
        features actually tested by the tree. This is mainly used for cpS.
        Since PySAT cardinality encodings add auxiliary variables, count these
        formulas with projection onto selector_vars.
    card_encoding:
        PySAT cardinality encoding type.
    """
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)
    n_tested_features = len(tested_features)

    if target_feature not in tested_features:
        raise ValueError(
            f"target_feature={target_feature} is not tested by the tree."
        )
    if cardinality is not None and not 1 <= cardinality <= n_tested_features:
        raise ValueError(f"cardinality must be in [1, {n_tested_features}].")

    tree = clf.tree_
    target_class = clf.predict(x_arr.reshape(1, -1))[0]
    leaves = [u for u in range(tree.node_count) if is_leaf(tree, u)]
    opposite_leaves = [u for u in leaves if leaf_label(clf, u) != target_class]

    if not opposite_leaves:
        raise ValueError(
            "No opposite-class leaves for this prediction."
        )

    cnf = CNF()
    vpool = IDPool()
    selector_by_feature = {j: _selector(vpool, j) for j in tested_features}
    selectors = [selector_by_feature[j] for j in tested_features]

    # Root is active in both copies; target feature must be in S.
    cnf.append([_active(vpool, 1, 0)])
    cnf.append([_active(vpool, 2, 0)])
    cnf.append([selector_by_feature[target_feature]])

    # Propagate reachability through the tree in both copies.
    for node in range(tree.node_count):
        if is_leaf(tree, node):
            continue

        j = int(tree.feature[node])
        # For an internal sklearn node, j is necessarily in tested_features.
        selector_j = selector_by_feature[j]

        children = ((int(tree.children_left[node]), True), (int(tree.children_right[node]), False))
        for child, is_left in children:
            consistent = branch_matches_instance(float(x_arr[j]), float(tree.threshold[node]), is_left)

            for copy_id in (1, 2):
                p = _active(vpool, copy_id, node)
                q = _active(vpool, copy_id, child)

                # Copy 1: S is fixed. Copy 2: S \ {i} is fixed, so i is free.
                if consistent or (copy_id == 2 and j == target_feature):
                    _add_iff(cnf, q, p)
                else:
                    _add_iff_and_not(cnf, q, p, selector_j)

    # d^b means no opposite-labelled leaf is reachable in copy b.
    for copy_id in (1, 2):
        opposite_acts = [_active(vpool, copy_id, leaf) for leaf in opposite_leaves]
        _add_waxp_definition(cnf, _waxp(vpool, copy_id), opposite_acts)

    # Crit(i,S): copy 1 is a WAXp, but copy 2 is not.
    cnf.append([_waxp(vpool, 1)])
    cnf.append([-_waxp(vpool, 2)])

    if cardinality is not None:
        card = CardEnc.equals(
            lits=selectors,
            bound=int(cardinality),
            vpool=vpool,
            encoding=card_encoding,
        )
        cnf.extend(card.clauses)

    crit_cnf = CriticalityCNF(
        cnf=cnf,
        n_vars=vpool.top,
        selector_vars=selectors,
    )

    return TreeEncoding(
        crit_cnf=crit_cnf,
        target_feature=target_feature,
        target_class=target_class,
        tested_features=tested_features,
        opposite_leaves=opposite_leaves,
    )


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------


def compute_cpU_enc_tree(
    clf,
    x: Sequence[float],
    target_feature: int,
    *,
    ganak_bin: str | Path = "ganak",
    tmp_dir: Optional[str | Path] = None,
    timeout: Optional[float] = None,
    keep_dimacs: bool = False,
    dimacs_stem: Optional[str | Path] = None,
) -> Fraction:
    """Compute cpU(i; E) by ordinary model counting over tested features."""
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)
    n_tested_features = len(tested_features)

    if target_feature not in tested_features:
        return Fraction(0, 1)
    if is_trivial_constant_case(clf, x_arr):
        return Fraction(0, 1)

    start_time = time.perf_counter()
    remaining = timeout

    tree_enc = _build_tree_encoding(clf, x_arr, target_feature)

    is_unsat = _is_unsat(tree_enc.crit_cnf)
    if timeout is not None:
        elapsed = time.perf_counter() - start_time
        remaining = timeout - elapsed
        if remaining <= 0:
            raise TimeoutError(
                f"cpU timeout budget exhausted after SAT precheck "
                f"(budget={timeout} seconds)."
            )

    if is_unsat:
        return Fraction(0, 1)

    count = do_model_counting(
        tree_enc.crit_cnf,
        ganak_bin=ganak_bin,
        project_to_selectors=False,
        tmp_dir=tmp_dir,
        timeout=remaining,
        keep_dimacs=keep_dimacs,
        dimacs_stem=dimacs_stem,
    )

    return Fraction(count, 2 ** (n_tested_features - 1))


def compute_cpS_enc_tree(
    clf,
    x: Sequence[float],
    target_feature: int,
    *,
    ganak_bin: str | Path = "ganak",
    tmp_dir: Optional[str | Path] = None,
    timeout: Optional[float] = None,
    keep_dimacs: bool = False,
    dimacs_stem: Optional[str | Path] = None,
) -> Fraction:
    """Compute cpS(i; E) by projected model counting over tested features."""
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)
    n_tested_features = len(tested_features)

    if target_feature not in tested_features:
        return Fraction(0, 1)
    if is_trivial_constant_case(clf, x_arr):
        return Fraction(0, 1)

    total = Fraction(0, 1)

    start_time = time.perf_counter()

    # If no critical subset exists, return a score of 0.
    base_enc = _build_tree_encoding(clf, x_arr, target_feature)
    is_unsat = _is_unsat(base_enc.crit_cnf)
    if timeout is not None:
        elapsed = time.perf_counter() - start_time
        if elapsed >= timeout:
            raise TimeoutError(
                f"cpS timeout budget exhausted after base SAT precheck "
                f"(budget={timeout} seconds)."
            )
    if is_unsat:
        return Fraction(0, 1)
    del base_enc

    for k in range(1, n_tested_features + 1):
        remaining = None
        if timeout is not None:
            elapsed = time.perf_counter() - start_time
            remaining = timeout - elapsed
            if remaining <= 0:
                raise TimeoutError(
                    f"cpS timeout budget exhausted before cardinality k={k} "
                    f"(budget={timeout} seconds)."
                )

        tree_enc = _build_tree_encoding(clf, x_arr, target_feature, cardinality=k)

        is_unsat = _is_unsat(tree_enc.crit_cnf)
        if timeout is not None:
            elapsed = time.perf_counter() - start_time
            remaining = timeout - elapsed
            if remaining <= 0:
                raise TimeoutError(
                    f"cpS timeout budget exhausted after SAT precheck for cardinality {k} "
                    f"(budget={timeout} seconds)."
                )

        if is_unsat:
            count_k = 0
        else:
            count_k = do_model_counting(
                tree_enc.crit_cnf,
                ganak_bin=ganak_bin,
                project_to_selectors=True,
                tmp_dir=tmp_dir,
                timeout=remaining,
                keep_dimacs=keep_dimacs,
                dimacs_stem=(f"{dimacs_stem}_k_{k}" if dimacs_stem is not None else None),
            )
        total += Fraction(count_k, n_tested_features * comb(n_tested_features - 1, k - 1))

    return total
