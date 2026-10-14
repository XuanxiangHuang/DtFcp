"""
mc_utils.py

Shared DIMACS/GANAK utilities for CNF-based model-counting methods.

This module is intended to be used by both:
- enc_tree_mc.py   : explicit tree encoding
- enc_dsets_mc.py  : disagreement-set encoding

The encoding modules build CNF objects and selector-variable lists.
This module only handles DIMACS writing, GANAK execution, timeout/error
handling, and exact-count parsing.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Optional
from uuid import uuid4
from pysat.formula import CNF


__all__ = [
    "CriticalityCNF",
    "do_model_counting",
]


@dataclass(frozen=True)
class CriticalityCNF:
    """Generic CNF container for a criticality encoding.

    The selector variables represent the sampled feature subset S.
    The encoding modules are responsible for setting n_vars, usually using
    vpool.top, so that all auxiliary and selector variables are declared in
    DIMACS.
    """

    cnf: CNF
    n_vars: int
    selector_vars: list[int]

    @property
    def n_clauses(self) -> int:
        return len(self.cnf.clauses)


def _make_dimacs_path(
    *,
    tmp_dir: Optional[str | Path],
    dimacs_stem: Optional[str | Path],
) -> Path:
    """
    Create the DIMACS path used for one GANAK call.

    If dimacs_stem is provided, the resulting path is deterministic and may be
    overwritten by a later run with the same stem. If dimacs_stem is omitted, a
    fresh temporary filename is created.
    """
    base_dir = Path(tmp_dir) if tmp_dir is not None else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)

    if dimacs_stem is None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cnf", dir=base_dir, delete=False) as tmp:
            return Path(tmp.name)

    raw = str(dimacs_stem)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")

    if not safe:
        safe = f"encoding_{uuid4().hex}"

    return base_dir / f"{safe}.cnf"


def _write_dimacs_for_ganak(
    enc: CriticalityCNF,
    dimacs_path: str | Path,
    *,
    project_to_selectors: bool,
) -> None:
    """Write a CNF instance in the DIMACS format expected by GANAK.

        For ordinary model counting:
            c t mc
            p cnf ...
            <clauses>

        For projected model counting:
            c t pmc
            p cnf ...
            c p show <selector variables> 0
            <clauses>

    Projection is always over selector variables only.
    """
    path = Path(dimacs_path)

    with path.open("w", encoding="utf-8") as f:
        if project_to_selectors:
            f.write("c t pmc\n")
        else:
            f.write("c t mc\n")

        f.write(f"p cnf {enc.n_vars} {enc.n_clauses}\n")

        if project_to_selectors:
            if not enc.selector_vars:
                raise ValueError("Projected model counting requested, but selector_vars is empty.")
            f.write("c p show " + " ".join(map(str, enc.selector_vars)) + " 0\n")

        for clause in enc.cnf.clauses:
            f.write(" ".join(map(str, clause)) + " 0\n")


def _count_with_ganak(
    dimacs_path: str | Path,
    *,
    ganak_bin: str | Path = "ganak",
    timeout: Optional[float] = None,
    exact_nonprobabilistic: bool = True,
    expected_projection_size: Optional[int] = None,
) -> int:
    """Run GANAK on a DIMACS file and return the exact count."""
    cmd = [str(ganak_bin), "--mode", "0"]
    if exact_nonprobabilistic:
        cmd += ["--prob", "0"]
    cmd.append(str(dimacs_path))

    try:
        out = subprocess.run(
            cmd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise TimeoutError(
            f"GANAK timed out after {timeout} seconds.\n"
            f"Command: {' '.join(cmd)}"
        ) from e
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "GANAK failed.\n"
            f"Return code: {e.returncode}\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{e.stdout}\n"
            f"stderr:\n{e.stderr}"
        ) from e
    except FileNotFoundError as e:
        raise RuntimeError(f"GANAK binary not found: {ganak_bin}") from e
    except PermissionError as e:
        raise RuntimeError(f"GANAK binary is not executable: {ganak_bin}") from e

    if expected_projection_size is not None:
        # Check GANAK's reported projection-set size.
        m = re.search(r"CNF projection set size:\s*(\d+)", out.stdout)
        if m is None:
            raise RuntimeError(
                "Could not find GANAK projection-size line in stdout.\n"
                f"Command: {' '.join(cmd)}\n"
                f"stdout:\n{out.stdout}"
            )

        actual_projection_size = int(m.group(1))
        if actual_projection_size != expected_projection_size:
            raise RuntimeError(
                "Unexpected GANAK projection set size.\n"
                f"Expected: {expected_projection_size}\n"
                f"Actual: {actual_projection_size}\n"
                f"Command: {' '.join(cmd)}\n"
                f"stdout:\n{out.stdout}"
            )

    # Extract the exact model count from GANAK stdout.
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("c s exact"):
            return int(Fraction(line.split()[-1]))

    # Fallback for minor output-format differences.
    for line in out.stdout.splitlines():
        if "exact" in line.lower():
            numbers = re.findall(r"[-+]?\d+", line)
            if numbers:
                return int(numbers[-1])

    raise ValueError("Could not parse an exact model count from GANAK output.")


def do_model_counting(
    enc: CriticalityCNF,
    *,
    ganak_bin: str | Path,
    project_to_selectors: bool,
    tmp_dir: Optional[str | Path],
    timeout: Optional[float],
    keep_dimacs: bool = False,
    dimacs_stem: Optional[str | Path] = None,
) -> int:
    """Write DIMACS, call GANAK, and delete the file unless keep_dimacs=True."""
    dimacs_path = _make_dimacs_path(tmp_dir=tmp_dir, dimacs_stem=dimacs_stem)

    try:
        _write_dimacs_for_ganak(
            enc,
            dimacs_path,
            project_to_selectors=project_to_selectors,
        )

        expected_projection_size = (
            len(enc.selector_vars) if project_to_selectors else enc.n_vars
        )

        return _count_with_ganak(
            dimacs_path,
            ganak_bin=ganak_bin,
            timeout=timeout,
            expected_projection_size=expected_projection_size,
        )
    finally:
        if keep_dimacs:
            print(f"Kept DIMACS file: {dimacs_path}")
        else:
            Path(dimacs_path).unlink(missing_ok=True)
