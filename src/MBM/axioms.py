from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp

DNF = list[list[int]]


def _implies(S: sp.csr_matrix):
    """i ⊑ j test on the boolean closure matrix (S[i, j] = 1 iff F_i ⊑ F_j, i != j)."""
    S = S.tocsr()

    def imp(i: int, j: int) -> bool:
        return i == j or bool(S[i, j])

    return imp


def shorten_dnf(dnf: DNF, S: sp.csr_matrix) -> DNF:
    """Equivalence-preserving (modulo the TBox) shortening of a DNF over the
    features indexed by S."""
    imp = _implies(S)
    out: DNF = []
    # an empty conjunction (cluster with no feature above θ_p) is evaluated as
    # ⊥ in MBM/dnf.py (and not counted in axiom_n_disjuncts): dropped
    for conj in (c for c in dnf if len(c) > 0):
        conj = list(dict.fromkeys(int(i) for i in conj))  # duplicates, keep order
        keep = []
        for a, f in enumerate(conj):
            # f is redundant if some OTHER literal g implies it; for equivalent
            # literals (g ⊑ f and f ⊑ g) only the earlier one is kept
            redundant = any(imp(g, f) and (not imp(f, g) or b < a)
                            for b, g in enumerate(conj) if b != a)
            if not redundant:
                keep.append(f)
        out.append(keep)

    def subsumed(d1, d2):  # d1 ⊑ d2
        return all(any(imp(g, f) for g in d1) for f in d2)

    final = []
    for a, d1 in enumerate(out):
        redundant = any(subsumed(d1, d2) and (not subsumed(d2, d1) or b < a)
                        for b, d2 in enumerate(out) if b != a)
        if not redundant:
            final.append(d1)
    return final


def parse_dl_dnf(s: str, name_to_idx: dict[str, int]) -> DNF:
    """Inverse of dnf.dnf_to_dl for positive DNFs: '(A ⊓ B) ⊔ C' -> [[a, b], [c]].
    '⊥' -> []; '⊤' -> [[]]. Raises KeyError on unknown names."""
    s = (s or "").strip()
    if s in ("", "⊥") or s != s:  # NaN
        return []
    dnf = []
    for d in s.split(" ⊔ "):
        d = d.strip()
        if d.startswith("(") and d.endswith(")"):
            d = d[1:-1]
        dnf.append([] if d == "⊤" else [name_to_idx[x.strip()] for x in d.split(" ⊓ ")])
    return dnf


def dnf_extension_csr(X: sp.csr_matrix, dnf: DNF) -> np.ndarray:
    """Members of a DNF on a sparse boolean matrix (empty conjunction = ⊥, as in
    MBM/dnf.py)."""
    X = X.tocsc()
    out = np.zeros(X.shape[0], dtype=bool)
    for conj in dnf:
        if not conj:
            continue
        cnt = np.asarray(X[:, conj].sum(axis=1)).ravel()
        out |= cnt == len(conj)
    return out


def size(dnf: DNF) -> tuple[int, int]:
    return sum(1 for c in dnf if c), int(sum(len(c) for c in dnf))


def shorten_row(axiom: str, name_to_idx: dict[str, int], names: Sequence[str],
                S: sp.csr_matrix) -> tuple[str, DNF, DNF]:
    from .dnf import dnf_to_dl

    dnf = parse_dl_dnf(axiom, name_to_idx)
    short = shorten_dnf(dnf, S)
    return dnf_to_dl(short, names), dnf, short
