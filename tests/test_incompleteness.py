"""
Unit tests for MBM/incompleteness.py.

    python3 tests/test_incompleteness.py
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from MBM.incompleteness import hide_labels, hide_memberships  # noqa: E402

errors = []


def check(name, cond, info=""):
    print(("OK   " if cond else "FAIL ") + name + (f"  {info}" if info else ""))
    if not cond:
        errors.append(name)


rng = np.random.RandomState(0)
X = (rng.rand(4000, 8) < 0.3).astype(np.uint8)

# --- incompleteness: implications F0 ⊑ F1 ⊑ F2 (materialised data)
Xm = X.copy()
Xm[:, 1] |= Xm[:, 0]
Xm[:, 2] |= Xm[:, 1]
S = sp.csr_matrix(([1, 1, 1], ([0, 0, 1], [1, 2, 2])), shape=(8, 8), dtype=bool)
Xc, st = hide_memberships(Xm, 0.3, seed=1, implications=S)
check("never adds memberships", bool(np.all(Xc <= Xm)))
check("re-closure: F0 kept => F1, F2 kept", bool(np.all(Xc[Xc[:, 0] == 1][:, [1, 2]] == 1)))
check("effective < raw hidden share", st["hidden_effective"] < st["hidden_raw"], str(st))
Xr, st2 = hide_memberships(Xm, 0.3, seed=1, implications=None)
check("no re-closure: hidden share ≈ ρ", abs(st2["hidden_effective"] - 0.3) < 0.02, str(st2))
Xa, _ = hide_memberships(Xm, 0.3, seed=1, implications=S)
check("same seed => same incomplete KG", np.array_equal(Xa, Xc))

# --- label hiding (positive-unlabelled)
yl = (rng.rand(5000) < 0.2).astype(int)
yh, st3 = hide_labels(yl, 0.3, seed=3)
check("label hiding: only positives hidden", bool(np.all(yh <= yl)))
check("label hiding: share ≈ ρ", abs(1 - yh.sum() / yl.sum() - 0.3) < 0.03, str(st3))
check("label hiding: ρ = 0 is the identity", np.array_equal(hide_labels(yl, 0.0, seed=3)[0], yl))
check("label hiding: reproducible", np.array_equal(hide_labels(yl, 0.3, seed=3)[0], yh))

print("INCOMPLETENESS TESTS", "OK" if not errors else f"FAILED: {errors}")
sys.exit(1 if errors else 0)
