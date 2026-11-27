"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Incompleteness experiments (NEW module): how do the models degrade when the
knowledge graph is MORE incomplete than it already is?

The KG is already incomplete (open-world assumption): the labels and the
complete-data runs use the memberships available in the materialised KG.
Here a share ρ of the feature memberships is additionally hidden from the
model INPUT, in the training and the test folds alike (the whole KG is less
complete), while the LABELS stay those of the available KG (the memberships
the models should recover).

Model of the missing information (re-closure, default):
  1. each membership F_i(a) in the input is hidden independently with
     probability ρ (missing asserted facts);
  2. the memberships entailed by the remaining ones through the TBox are
     restored (reasoning on what is left): if FullProfessor(a) survives and
     FullProfessor ⊑ Professor, then Professor(a) is restored; the same for
     ∃p.⊤ ⊑ ∃q.⊤ (p ⊑ q) and C ⊑ ∃p.X.
  Without step 2 the input could contain FullProfessor(a) without
  Professor(a), a state that a materialised KG never contains. Step 2 can be
  disabled (purely random removal) with train_evaluate.py --no-reclosure.
  The restored memberships are always a subset of the original ones.

Design choices, kept fixed for comparability across ρ:
  * the feature selection is computed on the available KG, so every ρ uses
    the same input features;
  * one mask per dataset and ρ (seeded): all the targets, models and folds see
    the same incomplete KG, so the comparisons stay paired;
  * the effective share of hidden memberships (after re-closure, which restores
    part of them) is logged and stored in run_config.json.

LABEL HIDING (positive-unlabelled setting, train_evaluate.py --label-hiding ρ)
-----------------------------------------------------------------------------
Under OWA a missing class assertion does not mean "negative": in a real KG the
labels themselves are incomplete. Here each positive label of the TRAINING
folds is hidden (set to 0, i.e. "unlabelled") with probability ρ, uniformly at
random ("selected completely at random", SCAR). The input X is untouched and
the TEST labels are complete, so the models are scored on the true
memberships. The axiom thresholds (θ_p, θ_μ) are selected on the hidden
training labels too: a model never sees the complete labels.
Expected effects (to be measured): the HB axioms come from the mixture fitted
on the labelled positives, still a random sample of the positives; a
discriminative model trained on labelled-vs-rest keeps its ranking but its
probabilities shrink by the labelled share (Elkan & Noto, 2008).
"""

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
