"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Evaluation of DNF class expressions over the Boolean encoding (NEW module).

Both the TARGET classes and the AXIOMS extracted from the models (paper,
Sects. 3.2 and 4.2) are disjunctions of conjunctions of features:

    C  ≡  ⊔_k  ⊓_{i ∈ F_k}  F_i            represented as  [[i, ...], [j, ...], ...]

Because every column of the encoding is exactly the set of individuals entailed
to belong to a feature (the KG is materialised), the extension of such an
expression is obtained with Boolean operations on columns. This is what the
conference code computed with `cls.instances()` + Python set operations
(`rule_helpers.py`, `ontology.py`), but here it is vectorised: for each of the
81 (θ_μ, θ_p) grid points, per fold, model and target, the old code iterated
over Owlready2 instances, which does not scale to JDSet.

Semantics of degenerate expressions (kept IDENTICAL to the conference code):
* an empty conjunction contributes NO individual (old HardRulePredictionWrapper
  skipped disjuncts with no classes, SimpleRulePredictionWrapper returned the
  empty set). Note that logically ⊓∅ = ⊤; we keep the old convention so that
  results are comparable, and flag it in doc/REFACTORING_NOTES.md.
* an empty disjunction is ⊥.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp

DNF = Sequence[Sequence[int]]


def _column(X, j: int) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X[:, j].toarray()).ravel().astype(bool)
    return np.asarray(X[:, j]).astype(bool)


def conjunction_extension(X, literals: Sequence[int]) -> np.ndarray:
    n = X.shape[0]
    if len(literals) == 0:
        return np.zeros(n, dtype=bool)
    if not sp.issparse(X):
        return np.all(np.asarray(X)[:, list(literals)].astype(bool, copy=False), axis=1)
    out = _column(X, literals[0]).copy()
    for j in literals[1:]:
        out &= _column(X, j)
    return out


def dnf_extension(X, dnf: DNF) -> np.ndarray:
    n = X.shape[0]
    out = np.zeros(n, dtype=bool)
    for conj in dnf:
        if len(conj) > 0:
            out |= conjunction_extension(X, conj)
    return out


def dnf_to_dl(dnf: DNF, names: Sequence[str]) -> str:
    """Human readable DL rendering, e.g. (A ⊓ ∃p.⊤) ⊔ B."""
    if not dnf:
        return "⊥"
    parts = []
    for conj in dnf:
        if len(conj) == 0:
            parts.append("⊤")
        elif len(conj) == 1:
            parts.append(names[conj[0]])
        else:
            parts.append("(" + " ⊓ ".join(names[i] for i in conj) + ")")
    return " ⊔ ".join(parts)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0
