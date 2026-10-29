"""
enc_dsets_mc.py

Disagreement-Set Encoding (ENC2) + model counting for feature criticality
in scikit-learn decision trees.
Can try different cardinality encoding: totalizer (our default choice), mtotalizer, kmtotalizer.

Conventions
-----------
- scikit-learn feature indices are 0-based: 0, ..., n_features - 1.
- The paper notation X_1, ..., X_n corresponds to Python indices 0, ..., n-1.
- SAT variables are allocated by PySAT's IDPool and are positive integers.
- In the disagreement-set encoding, selector variables are allocated
  only for features in V_i, i.e., features appearing in the reduced fix/free
  disagreement-set families. Their names still use the original feature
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
from sklearn.tree import DecisionTreeClassifier

import networkx as nx
from networkx.algorithms.approximation import treewidth_min_fill_in

from mc_utils import CriticalityCNF, do_model_counting

from dt_utils import (
    get_tested_features,
    validate_inputs,
    is_trivial_constant_case,
    opposite_leaf_disagreement_sets,
)


__all__ = [
    "DsetsEncoding",
    "compute_cpU_enc_dsets",
    "compute_cpS_enc_dsets",
]


@dataclass(frozen=True)
class DsetsEncoding:
    """Disagreement-set encoding for Crit(i,S;E)."""

    cnf_fix: CriticalityCNF
    cnf_free: CriticalityCNF
    target_feature: int
    target_class: object
    tested_features: list[int]
    dsets_fix: list[frozenset[int]]
    dsets_free: list[frozenset[int]]
    V_i: list[int]

    def stats(self) -> dict:
        """Return formula-size and incidence-treewidth statistics."""
        tau_fix_ub = _incidence_treewidth_min_fill_upper_bound(self.dsets_fix)
        tau_free_ub = _incidence_treewidth_min_fill_upper_bound(self.dsets_free)

        return {
            "V_i_size": len(self.V_i),
            "num_vars_fix": self.cnf_fix.n_vars,
            "num_clauses_fix": self.cnf_fix.n_clauses,
            "num_vars_free": self.cnf_free.n_vars,
            "num_clauses_free": self.cnf_free.n_clauses,
            "tau_fix_ub": tau_fix_ub,
            "tau_free_ub": tau_free_ub,
            "tau_max_ub": max(tau_fix_ub, tau_free_ub),
        }


def _is_unsat(crit_cnf: CriticalityCNF) -> bool:
    # We observed that GANAK may crash on UNSAT formulas, so we check satisfiability first.
    with Solver(bootstrap_with=crit_cnf.cnf.clauses) as solver:
        return not solver.solve()


def _incidence_treewidth_min_fill_upper_bound(
    dsets: list[frozenset[int]],
) -> int:
    """
    Compute a min-fill upper bound on the incidence treewidth.

    Variable nodes are ("x", j), clause nodes are ("c", t), and
    ("x", j) is adjacent to ("c", t) iff j belongs to the t-th set.
    This is a heuristic upper bound, not exact treewidth.
    """
    G = nx.Graph()

    for t, F in enumerate(dsets):
        clause_node = ("c", t)
        G.add_node(clause_node)

        for j in F:
            var_node = ("x", j)
            G.add_edge(var_node, clause_node)

    if G.number_of_nodes() == 0:
        return 0

    width, _ = treewidth_min_fill_in(G)
    return int(width)


def _minimize_family(
    dsets: list[frozenset[int]],
) -> list[frozenset[int]]:
    """Return the subset-minimal sets from a given family of sets."""
    sorted_dsets = sorted(set(dsets), key=lambda S: (len(S), tuple(sorted(S))))
    minimized: list[frozenset[int]] = []

    for S in sorted_dsets:
        if not any(M.issubset(S) for M in minimized):
            minimized.append(S)

    return minimized


def _build_cnf_for_dsets(
    dsets: list[frozenset[int]], 
    V_i: list[int], 
    cardinality: Optional[int]
) -> CriticalityCNF:
    """Construct a monotone CNF given a reduced disagreement-set family and variables V_i."""
    vpool = IDPool()
    selectors = [vpool.id(("P", j)) for j in V_i]
    cnf = CNF()

    for F in dsets:
        clause = [vpool.id(("P", j)) for j in F]
        if not clause:
            # An empty clause is logically False (unsatisfiable).
            cnf.append([])
        else:
            cnf.append(clause)

    if cardinality is not None and selectors:
        card = CardEnc.equals(
            lits=selectors,
            bound=cardinality,
            vpool=vpool,
            encoding=EncType.totalizer,
        )
        cnf.extend(card.clauses)

    return CriticalityCNF(
        cnf=cnf,
        n_vars=max(vpool.top, len(selectors)),
        selector_vars=selectors,
    )


def _build_dsets_encoding(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
    target_feature: int,
    *,
    cardinality: Optional[int] = None,
) -> DsetsEncoding:
    """Build the two disagreement-set encodings for Crit(i,S;E)."""
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)
    target_class = clf.predict(x_arr.reshape(1, -1))[0]

    # 1. Extract base disagreement sets D_l(v)
    base_dsets = opposite_leaf_disagreement_sets(clf, x_arr)

    # 2. Construct D_i^{fix} and D_i^{free}
    raw_fix = [D for D in base_dsets if target_feature not in D]
    dsets_fix = _minimize_family(raw_fix)

    raw_free = [D - {target_feature} for D in base_dsets]
    dsets_free = _minimize_family(raw_free)

    # 3. Identify V_i, the features appearing in either reduced family.
    V_i_set = set()
    for D in dsets_fix:
        V_i_set.update(D)
    for D in dsets_free:
        V_i_set.update(D)
    V_i = sorted(list(V_i_set))

    # 4. Construct Phi_i^{fix} and Phi_i^{free}
    cnf_fix = _build_cnf_for_dsets(dsets_fix, V_i, cardinality)
    cnf_free = _build_cnf_for_dsets(dsets_free, V_i, cardinality)

    return DsetsEncoding(
        cnf_fix=cnf_fix,
        cnf_free=cnf_free,
        target_feature=target_feature,
        target_class=target_class,
        tested_features=tested_features,
        dsets_fix=dsets_fix,
        dsets_free=dsets_free,
        V_i=V_i,
    )


def _trivial_count_for_dsets_size(
    dsets: list[frozenset[int]],
    m: int,
    k: int,
) -> Optional[int]:
    """
    Return the number of size-k hitting sets when it is trivial.

    Cases:
    - dsets contains empty set: unsatisfiable hitting-set CNF, count is 0.
    - dsets is empty family: every size-k subset is a hitting set.
    - k = 0 and dsets is nonempty: empty subset cannot hit any nonempty set.
    - k = m and all sets are nonempty: full subset hits every set.
    """
    if any(len(F) == 0 for F in dsets):
        return 0

    if not dsets:
        return comb(m, k)

    if k == 0:
        return 0

    if k == m:
        return 1

    return None


def _trivial_count_for_dsets_all_sizes(
    dsets: list[frozenset[int]],
    m: int,
) -> Optional[int]:
    """
    Return the total number of hitting sets over all subset sizes
    when it is trivial. Otherwise return None.
    """
    if any(len(F) == 0 for F in dsets):
        return 0

    if not dsets:
        return 2 ** m

    return None


def compute_cpU_enc_dsets(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
    target_feature: int,
    *,
    ganak_bin: str | Path = "ganak",
    tmp_dir: Optional[str | Path] = None,
    timeout: Optional[float] = None,
    keep_dimacs: bool = False,
    dimacs_stem: Optional[str | Path] = None,
) -> Fraction:
    """Compute cpU(i; E) by ordinary model counting over hitting sets."""
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)

    if target_feature not in tested_features:
        return Fraction(0, 1)
    if is_trivial_constant_case(clf, x_arr):
        return Fraction(0, 1)

    enc = _build_dsets_encoding(clf, x_arr, target_feature, cardinality=None)
    # Equal minimized families mean fixing/freeing i gives the same WAXps.
    if enc.dsets_fix == enc.dsets_free:
        return Fraction(0, 1)
    V_i_len = len(enc.V_i)

    start_time = time.perf_counter()
    remaining = timeout

    alpha_trivial = _trivial_count_for_dsets_all_sizes(enc.dsets_fix, V_i_len)
    if alpha_trivial is not None:
        alpha = alpha_trivial
    else:
        alpha = do_model_counting(
            enc.cnf_fix,
            ganak_bin=ganak_bin,
            project_to_selectors=False,
            tmp_dir=tmp_dir,
            timeout=remaining,
            keep_dimacs=keep_dimacs,
            dimacs_stem=(f"{dimacs_stem}_fix" if dimacs_stem else None),
        )

    if timeout is not None:
        elapsed = time.perf_counter() - start_time
        remaining = timeout - elapsed
        if remaining <= 0:
            raise TimeoutError(
                f"cpU timeout budget exhausted "
                f"(budget={timeout} seconds)."
            )

    beta_trivial = _trivial_count_for_dsets_all_sizes(enc.dsets_free, V_i_len)
    if beta_trivial is not None:
        beta = beta_trivial
    else:
        beta = do_model_counting(
            enc.cnf_free,
            ganak_bin=ganak_bin,
            project_to_selectors=False,
            tmp_dir=tmp_dir,
            timeout=remaining,
            keep_dimacs=keep_dimacs,
            dimacs_stem=(f"{dimacs_stem}_free" if dimacs_stem else None),
        )

    if beta > alpha:
        raise RuntimeError(
            f"Invalid counts: beta={beta} > alpha={alpha}."
        )

    return Fraction(alpha - beta, 2 ** V_i_len)


def compute_cpS_enc_dsets(
    clf: DecisionTreeClassifier,
    x: Sequence[float],
    target_feature: int,
    *,
    ganak_bin: str | Path = "ganak",
    tmp_dir: Optional[str | Path] = None,
    timeout: Optional[float] = None,
    keep_dimacs: bool = False,
    dimacs_stem: Optional[str | Path] = None,
) -> Fraction:
    """Compute cpS(i; E) by projected model counting over hitting sets."""
    x_arr, _ = validate_inputs(clf, x, target_feature)
    tested_features = get_tested_features(clf)
    n_tested_features = len(tested_features)

    if target_feature not in tested_features:
        return Fraction(0, 1)
    if is_trivial_constant_case(clf, x_arr):
        return Fraction(0, 1)

    base_enc = _build_dsets_encoding(clf, x_arr, target_feature, cardinality=None)
    # Skip every cardinality and counting call when i is never critical.
    if base_enc.dsets_fix == base_enc.dsets_free:
        return Fraction(0, 1)
    V_i_len = len(base_enc.V_i)
    q_i = n_tested_features - 1 - V_i_len

    total_score = Fraction(0, 1)
    start_time = time.perf_counter()

    for k in range(V_i_len + 1):
        # Count alpha_k.
        alpha_trivial = _trivial_count_for_dsets_size(base_enc.dsets_fix, V_i_len, k)

        if alpha_trivial is not None:
            alpha_k = alpha_trivial
        else:
            remaining = None
            if timeout is not None:
                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    raise TimeoutError(
                        f"cpS timeout budget exhausted before alpha_k={k} "
                        f"(budget={timeout} seconds)."
                    )

            cnf_fix_k = _build_cnf_for_dsets(
                base_enc.dsets_fix,
                base_enc.V_i,
                k,
            )

            is_unsat = _is_unsat(cnf_fix_k)
            if timeout is not None:
                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    raise TimeoutError(
                        f"cpS timeout budget exhausted after SAT precheck alpha_k={k} "
                        f"(budget={timeout} seconds)."
                    )

            if is_unsat:
                alpha_k = 0
            else:
                alpha_k = do_model_counting(
                    cnf_fix_k,
                    ganak_bin=ganak_bin,
                    project_to_selectors=True,
                    tmp_dir=tmp_dir,
                    timeout=remaining,
                    keep_dimacs=keep_dimacs,
                    dimacs_stem=(f"{dimacs_stem}_fix_k_{k}" if dimacs_stem else None),
                )

        # Count beta_k.
        beta_trivial = _trivial_count_for_dsets_size(base_enc.dsets_free, V_i_len, k)

        if beta_trivial is not None:
            beta_k = beta_trivial
        else:
            remaining = None
            if timeout is not None:
                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    raise TimeoutError(
                        f"cpS timeout budget exhausted before beta_k={k} "
                        f"(budget={timeout} seconds)."
                    )

            cnf_free_k = _build_cnf_for_dsets(
                base_enc.dsets_free,
                base_enc.V_i,
                k,
            )

            is_unsat = _is_unsat(cnf_free_k)
            if timeout is not None:
                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    raise TimeoutError(
                        f"cpS timeout budget exhausted after SAT precheck beta_k={k} "
                        f"(budget={timeout} seconds)."
                    )

            if is_unsat:
                beta_k = 0
            else:
                beta_k = do_model_counting(
                    cnf_free_k,
                    ganak_bin=ganak_bin,
                    project_to_selectors=True,
                    tmp_dir=tmp_dir,
                    timeout=remaining,
                    keep_dimacs=keep_dimacs,
                    dimacs_stem=(f"{dimacs_stem}_free_k_{k}" if dimacs_stem else None),
                )

        if beta_k > alpha_k:
            raise RuntimeError(f"Invalid counts: beta_k={beta_k} > alpha_k={alpha_k} for k={k}.")

        gamma_k = alpha_k - beta_k
        if gamma_k == 0:
            continue

        inner_sum = Fraction(0, 1)
        for l in range(q_i + 1):
            inner_sum += Fraction(
                comb(q_i, l),
                comb(n_tested_features - 1, k + l),
            )

        total_score += Fraction(gamma_k, n_tested_features) * inner_sum

    return total_score
