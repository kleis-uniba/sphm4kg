from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def hide_memberships(X: np.ndarray, rate: float, seed: int,
                     implications: sp.csr_matrix | None = None) -> tuple[np.ndarray, dict]:
    """Return (incomplete copy of X, statistics).

    Args:
        X: dense 0/1 matrix (N x D) of the model input (selected features).
        rate: probability ρ of hiding each membership (each 1 of X).
        seed: RNG seed (same seed -> same incomplete KG).
        implications: D x D boolean matrix S, S[i, j] = 1 iff F_i ⊑ F_j
            (transitively closed, see kg_data.implication_closure); None
            disables the re-closure.
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"missing rate must be in [0, 1), got {rate}")
    X = np.asarray(X)
    present = X.astype(bool)
    n_present = int(present.sum())
    if rate == 0.0:
        return X.copy(), {"rate": 0.0, "hidden_raw": 0.0, "hidden_effective": 0.0,
                          "restored": 0, "reclosure": implications is not None}

    rng = np.random.default_rng(seed)
    hide = (rng.random(X.shape, dtype=np.float32) < rate) & present
    kept = present & ~hide
    n_hidden_raw = int(hide.sum())

    restored = 0
    if implications is not None and implications.nnz:
        entailed = np.asarray((kept.astype(np.int32) @ implications.astype(np.int32)) > 0)
        # restore only memberships present in the available KG (sanity: in a
        # materialised KG every entailed membership is present anyway)
        new = entailed & present & ~kept
        restored = int(new.sum())
        kept |= new

    out = kept.astype(X.dtype)
    stats = {
        "rate": float(rate),
        "reclosure": implications is not None,
        "memberships_available": n_present,
        "hidden_raw": round(n_hidden_raw / max(n_present, 1), 5),
        "restored": restored,
        "hidden_effective": round(1 - int(kept.sum()) / max(n_present, 1), 5),
    }
    return out, stats


def hide_labels(y: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, dict]:
    """Return (training labels with a share `rate` of the positives hidden, stats).
    Positives are hidden independently with probability `rate` (SCAR); at least
    one positive is always kept, so that every model can still be fitted."""
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"label hiding rate must be in [0, 1), got {rate}")
    y = np.asarray(y).astype(int)
    out = y.copy()
    pos = np.flatnonzero(y == 1)
    if rate > 0 and len(pos):
        rng = np.random.default_rng(seed)
        hide = pos[rng.random(len(pos)) < rate]
        if len(hide) == len(pos):
            hide = hide[1:]
        out[hide] = 0
    return out, {"positives": int(len(pos)), "labelled": int(out.sum())}
