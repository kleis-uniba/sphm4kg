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
