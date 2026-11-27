"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Generation of artificial target classes (learning problems) -- JOURNAL VERSION.

The conference generator is preserved verbatim in
`src/legacy/target_generator_v1.py`; the full rationale of the redesign is in
`doc/TARGET_GENERATION.md`. Summary:

OLD METHOD (v1) AND ITS PROBLEMS
--------------------------------
v1 drew 2..6 random features and accepted their union only if it covered
between 35% and 65% of the individuals (rejection sampling), plus an ad-hoc
"uniqueness score" (at most 3 re-used feature ids over ALL targets).
1. Brute force with no budget: on large KGs (thousands of classes with small
   extensions) almost every random union is far from 50%, so the loop can run
   forever; there is no termination guarantee.
2. Artificial balance: forcing ~50% positives makes every problem a balanced
   partition, which is unrealistic for KG classes (rare by nature) and hides
   the behaviour of models on imbalanced problems.
3. No check of redundancy: A ⊔ B with A ⊑ B is accepted although it is just B;
   (A ⊓ B) with A ⊑ B is just A. "Disjunctive"/"hard" targets could thus
   degenerate to an atomic feature (a trivial problem).
4. No check of triviality: a union may coincide (or almost) with an existing
   feature (e.g. Professor ⊔ Lecturer ≈ Faculty).
5. Silent vocabulary mismatch: blocks were drawn from ALL non-empty features,
   while the models only see the features surviving VarianceThreshold(0.1),
   and nobody measured how much of each definition the models could express.
   (v2 keeps the full set for the definitions, see below, but measures it.)
6. Not reproducible: `np.random` was never seeded (`SEED` unused).
7. Other defects: a blocking `input()`; a `for ... else` bug; the hard phase
   disabled (N_HARD_TARGETS = 0); different individuals in the generator
   (data_props=False) and in the evaluation (data_props=True).

NEW METHOD (v2): coverage-guided construction of irredundant DNF targets
------------------------------------------------------------------------
Everything is computed EXTENSIONALLY on the (materialised) Boolean encoding,
over the FULL set of features (no variable reduction: the reduction is part of
the model pipeline and is applied later, in train_evaluate.py, which records
how many literals of each definition reach the models).
A target T ≡ ⊔_k ⊓_{i∈F_k} F_i is accepted only if it satisfies:

  (C1) prevalence:      |T|/N in a prevalence band [lo, hi] and |T| >= min_positives.
                        Bands are spread over the targets (default 5-15%,
                        15-30%, 30-50%) instead of forcing balanced partitions.
  (C2) irredundancy:    removing any disjunct, or any literal from a conjunction,
                        changes |T| by at least δ·|T| (each part is needed).
                        Moreover each literal of a conjunction must restrict
                        the others by at least γ (no A ⊓ B with A ⊑ B).
  (C3) non-triviality:  Jaccard(T, F_j) <= τ for every single feature F_j.
  (C4) diversity:       Jaccard(T, T') <= τ_div for every previous target T',
                        and each feature is used by at most `max_feature_reuse`
                        targets (replaces the v1 "uniqueness score").

Construction (no blind rejection sampling):
  * a prevalence band and a number of disjuncts k are assigned;
  * the disjunction is GROWN greedily: at each step only the blocks that add
    enough NEW individuals (novelty) and do not overshoot the upper bound are
    admissible, and one of them is sampled with probability proportional to
    its marginal coverage (randomised greedy set cover);
  * blocks are atomic features for SIMPLE targets and conjunctions of 2..3
    co-occurring features for HARD targets (sampled proportionally to their
    co-occurrence, so they are populated by construction);
  * SIMPLE targets can be ANCHORED to a parent feature P: the disjuncts are then
    chosen among the (extensional) sub-concepts of P, which produces realistic
    targets such as Lecturer ⊔ Professor (⊑ Employee);
  * a HARD block (conjunction) is discarded if it is ≈ a single feature
    (Jaccard > τ), e.g. Student ⊓ ∃degreeFrom.⊤ ≡ GraduateStudent in the data:
    otherwise a "hard" target could secretly be a simple one;
  * the candidate is pruned of redundant disjuncts and checked against C1-C4.
Each target gets a bounded number of attempts (seeded RNG), so the procedure
always terminates and is fully reproducible. If no valid target exists in the
assigned band (typical for HARD targets in the 30-50% band, since genuine
conjunctions are small), the other bands are tried, nearest first, and
`stats.band_fallback` is set; unmet quotas are reported in `generation_log`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .dnf import dnf_extension, dnf_to_dl
from .kg_data import Feature

log = logging.getLogger(__name__)

SIMPLE = "simple"
HARD = "hard"


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class TargetGenerationConfig:
    """All the knobs of the generator (stored in targets.json)."""

    seed: int = 42
    n_simple: int = 10
    n_hard: int = 10

    # (C1) prevalence bands, assigned round-robin to the targets of each kind
    prevalence_bins: tuple[tuple[float, float], ...] = ((0.05, 0.15), (0.15, 0.30), (0.30, 0.50))
    min_positives: int = 50

    # size of the definitions
    simple_disjuncts: tuple[int, int] = (2, 5)   # [min, max] disjuncts
    hard_disjuncts: tuple[int, int] = (2, 4)
    conjunct_size: tuple[int, int] = (2, 3)      # literals per conjunction (hard)

    # building blocks
    min_block_support: float = 0.005  # min. extension of a block, fraction of N
    min_novelty: float = 0.3          # a new disjunct must bring >= 30% new individuals
    min_restriction: float = 0.10     # γ: each literal removes >= 10% of the conjunction
    hard_pool_size: int = 1000        # candidate conjunctions sampled for HARD targets

    # (C2) irredundancy, (C3) non-triviality, (C4) diversity
    min_unique_coverage: float = 0.05  # δ
    max_feature_jaccard: float = 0.90  # τ
    max_target_jaccard: float = 0.80   # τ_div
    max_feature_reuse: int = 3

    # anchoring of simple targets to a parent concept
    anchor_probability: float = 0.5
    anchor_containment: float = 0.99  # |F ∩ P| >= 0.99 |F|  =>  F is a sub-concept of P

    max_attempts: int = 2000          # per target

    # order of generation. Both kinds share the feature-reuse budget
    # (max_feature_reuse), so the kind generated first gets first pick of the
    # features. hard_first=True avoids that simple targets exhaust the features
    # needed for genuine conjunctions (e.g. ERA: 1 hard target with simple
    # first, 5 when hard targets have the whole budget).
    hard_first: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prevalence_bins"] = [list(b) for b in self.prevalence_bins]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TargetGenerationConfig":
        d = dict(d)
        if "prevalence_bins" in d:
            d["prevalence_bins"] = tuple(tuple(b) for b in d["prevalence_bins"])
        for k in ("simple_disjuncts", "hard_disjuncts", "conjunct_size"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


# Preset mimicking the v1 problem distribution (balanced 35-65%, 2-6 disjuncts,
# conjunctions of 2-3), but with the v2 guarantees. Useful for comparability.
LEGACY_LIKE = TargetGenerationConfig(
    prevalence_bins=((0.35, 0.65),),
    simple_disjuncts=(2, 6),
    hard_disjuncts=(2, 6),
    conjunct_size=(2, 3),
    anchor_probability=0.0,
)


@dataclass
class Target:
    name: str
    kind: str
    dnf: list[list[int]]           # indices into the FULL feature list of the encoding
    prevalence_bin: tuple[float, float]
    anchor: int | None
    stats: dict = field(default_factory=dict)


# =============================================================================
# Generator
# =============================================================================


class TargetGenerator:
    """Coverage-guided generator of irredundant DNF target classes.

    Args:
        X: sparse (N x D) boolean matrix of the FULL set of features of the
           encoding (no variable reduction: that is a step of the model
           pipeline, applied later by train_evaluate.py).
        names: names of the D features.
        cfg: TargetGenerationConfig.

    Two feature spaces are used internally:
      * the FULL space (all D features): non-triviality checks (C3) compare the
        targets and the conjunctions with EVERY feature, and the definitions of
        the accepted targets are stored with full-space indices;
      * the BLOCK space: only the features with support >= min_block_support
        can be building blocks. A rarer feature could not satisfy the
        irredundancy constraint (C2) anyway, and restricting the search keeps
        it fast on KGs with tens of thousands of classes (e.g. YAGO3-10).
    """

    def __init__(self, X: sp.spmatrix, names: list[str], cfg: TargetGenerationConfig):
        self.cfg = cfg
        X_full = sp.csc_matrix(X, dtype=bool)
        self.N = X_full.shape[0]
        self.min_block = max(int(np.ceil(cfg.min_block_support * self.N)), 1)
        # full space
        self.Xfull_i = X_full.astype(np.int32)
        self.support_full = np.asarray(X_full.sum(axis=0)).ravel().astype(np.int64)
        self.names_full = list(names)
        # block space (everything below works on it)
        self.bidx = np.flatnonzero(self.support_full >= self.min_block)
        self.X = X_full[:, self.bidx].tocsc()
        self.Xi = self.X.astype(np.int32)            # for fast intersections (X^T v)
        self.names = [self.names_full[j] for j in self.bidx]
        self.D = len(self.bidx)
        self.support = self.support_full[self.bidx]
        self.rng = np.random.default_rng(cfg.seed)
        log.info("Target generation: %d features in total, %d usable as building blocks "
                 "(support >= %d)", X_full.shape[1], self.D, self.min_block)

        self.targets: list[Target] = []
        self._target_vecs: list[np.ndarray] = []
        self._signatures: set = set()
        self.feature_use = np.zeros(self.D, dtype=np.int64)
        self.log: dict = {SIMPLE: [], HARD: []}

    # ----------------------------------------------------------------- helpers
    def _col(self, j: int) -> np.ndarray:
        out = np.zeros(self.N, dtype=bool)
        out[self.X.indices[self.X.indptr[j]:self.X.indptr[j + 1]]] = True
        return out

    def _max_jaccard_full(self, v: np.ndarray) -> tuple[float, int]:
        """Max Jaccard similarity between v and ANY feature of the full space."""
        inter = np.asarray(self.Xfull_i.T @ v.astype(np.int32)).ravel()
        jac = inter / np.maximum(self.support_full + int(v.sum()) - inter, 1)
        j = int(jac.argmax())
        return float(jac[j]), j

    def _intersections(self, v: np.ndarray, M: sp.csc_matrix | None = None) -> np.ndarray:
        """|block_j ∩ v| for all blocks j (one sparse mat-vec)."""
        M = self.Xi if M is None else M
        return np.asarray(M.T @ v.astype(np.int32)).ravel()

    def _band(self, b: tuple[float, float]) -> tuple[int, int]:
        lo = max(int(np.ceil(b[0] * self.N)), self.cfg.min_positives)
        hi = int(np.floor(b[1] * self.N))
        return lo, hi

    def _reusable(self, literals) -> bool:
        return all(self.feature_use[j] < self.cfg.max_feature_reuse for j in literals)

    # ------------------------------------------------------- building blocks
    def _sample_conjunction(self, lo_block: int, hi_block: int) -> tuple[list[int], np.ndarray] | None:
        """Sample a conjunction of co-occurring features (a HARD building block).

        Literal 1 is uniform among admissible features; each further literal is
        drawn proportionally to its co-occurrence with the current conjunction,
        among the features that (i) keep the conjunction populated and
        (ii) restrict it by at least γ while being restricted by it by at least γ
        (so neither literal is extensionally subsumed by the other).
        """
        cfg = self.cfg
        g = cfg.min_restriction
        size = int(self.rng.integers(cfg.conjunct_size[0], cfg.conjunct_size[1] + 1))
        first = np.flatnonzero((self.support >= lo_block) & (self.feature_use < cfg.max_feature_reuse))
        if len(first) == 0:
            return None
        lits = [int(self.rng.choice(first))]
        vec = self._col(lits[0])
        for _ in range(size - 1):
            inter = self._intersections(vec)
            cur = vec.sum()
            ok = (inter >= lo_block) & (inter <= (1 - g) * cur) & (inter <= (1 - g) * self.support)
            ok &= self.feature_use < cfg.max_feature_reuse
            ok[lits] = False
            cand = np.flatnonzero(ok)
            if len(cand) == 0:
                return None
            w = inter[cand].astype(float)
            j = int(self.rng.choice(cand, p=w / w.sum()))
            lits.append(j)
            vec &= self._col(j)
        if not (lo_block <= vec.sum() <= hi_block):
            return None
        # literal-level necessity inside the conjunction (earlier literals may
        # have become redundant after adding later ones)
        for l in lits:
            others = [x for x in lits if x != l]
            wider = np.logical_and.reduce([self._col(x) for x in others])
            if vec.sum() > (1 - g) * wider.sum():
                return None
        # the conjunction must not be (almost) another atomic feature, e.g.
        # Student ⊓ ∃degreeFrom.⊤ ≡ GraduateStudent in the data: such a block
        # would make a "hard" target secretly simple
        if self._max_jaccard_full(vec)[0] > cfg.max_feature_jaccard:
            return None
        return sorted(lits), vec

    def _hard_pool(self, hi: int):
        """Pool of distinct candidate conjunctions with support in [min_block, hi]."""
        defs, rows, cols, seen = [], [], [], set()
        tries = 0
        while len(defs) < self.cfg.hard_pool_size and tries < 20 * self.cfg.hard_pool_size:
            tries += 1
            res = self._sample_conjunction(self.min_block, hi)
            if res is None:
                continue
            lits, vec = res
            key = hashlib.blake2b(np.flatnonzero(vec).tobytes(), digest_size=12).digest()
            if tuple(lits) in seen or key in seen:
                continue
            seen.add(tuple(lits))
            seen.add(key)
            nz = np.flatnonzero(vec)
            rows.append(nz)
            cols.append(np.full(len(nz), len(defs)))
            defs.append(lits)
        if not defs:
            return [], None
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        M = sp.csc_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                          shape=(self.N, len(defs)))
        return defs, M

    # ------------------------------------------------- growing a disjunction
    def _grow(self, B: sp.csc_matrix, allowed: np.ndarray, lo: int, hi: int,
              k_range: tuple[int, int]) -> list[int] | None:
        """Randomised greedy construction of a disjunction of blocks.

        Returns the indices of the chosen blocks or None.
        """
        cfg = self.cfg
        sup = np.asarray(B.sum(axis=0)).ravel()
        k_target = int(self.rng.integers(k_range[0], k_range[1] + 1))
        min_gain = max(int(np.ceil(cfg.min_unique_coverage * lo)), 1)

        # the first block must leave room for at least one more disjunct
        first = np.flatnonzero(allowed & (sup >= min_gain) & (sup <= hi - min_gain))
        if len(first) == 0:
            return None
        chosen = [int(self.rng.choice(first))]
        covered = np.zeros(self.N, dtype=bool)
        covered[B.indices[B.indptr[chosen[0]]:B.indptr[chosen[0] + 1]]] = True

        while len(chosen) < k_range[1]:
            n_cov = int(covered.sum())
            if len(chosen) >= k_target and n_cov >= lo:
                break
            gain = sup - self._intersections(covered, B)
            ok = allowed & (gain >= min_gain) & (gain >= cfg.min_novelty * sup) & (n_cov + gain <= hi)
            ok[chosen] = False
            cand = np.flatnonzero(ok)
            if len(cand) == 0:
                break
            w = gain[cand].astype(float)
            j = int(self.rng.choice(cand, p=w / w.sum()))
            chosen.append(j)
            covered[B.indices[B.indptr[j]:B.indptr[j + 1]]] = True
        return chosen

    # ------------------------------------------------------------ validation
    def _prune_and_check(self, dnf: list[list[int]], kind: str, lo: int, hi: int,
                         k_min: int, anchor: int | None) -> tuple[list[list[int]], dict] | None:
        cfg = self.cfg
        # (C2a) drop disjuncts that are (almost) covered by the others, smallest
        # unique contribution first, until all are needed
        while True:
            exts = [dnf_extension(self.X, [c]) for c in dnf]
            T = np.logical_or.reduce(exts)
            nT = int(T.sum())
            counts = np.sum(exts, axis=0)
            unique = [int(np.count_nonzero(e & (counts == 1))) for e in exts]
            worst = int(np.argmin(unique))
            if unique[worst] >= cfg.min_unique_coverage * nT or len(dnf) <= 1:
                break
            dnf = dnf[:worst] + dnf[worst + 1:]
        reasons = []
        if len(dnf) < k_min:
            reasons.append("too few disjuncts")
        # (C1) prevalence
        if not (lo <= nT <= hi):
            reasons.append("prevalence")
        if reasons:
            return None, reasons

        # (C2b) literal necessity at target level (hard targets)
        if kind == HARD:
            for i, conj in enumerate(dnf):
                for l in conj:
                    wider = [x for x in conj if x != l]
                    extra = np.count_nonzero(dnf_extension(self.X, [wider]) & ~T)
                    if extra < cfg.min_unique_coverage * nT:
                        return None, ["redundant literal"]

        # (C3) non-triviality w.r.t. every single feature (full space)
        max_jac, closest = self._max_jaccard_full(T)
        if max_jac > cfg.max_feature_jaccard:
            return None, ["≈ single feature " + self.names_full[closest]]

        # (C4) diversity w.r.t. previous targets
        max_tjac = 0.0
        for v in self._target_vecs:
            u = np.count_nonzero(v | T)
            max_tjac = max(max_tjac, np.count_nonzero(v & T) / u if u else 1.0)
        if max_tjac > cfg.max_target_jaccard:
            return None, ["too similar to a previous target"]
        sig = tuple(sorted(tuple(c) for c in dnf))
        if sig in self._signatures:
            return None, ["duplicate definition"]

        stats = {
            "n_positives": nT,
            "prevalence": round(nT / self.N, 5),
            "n_disjuncts": len(dnf),
            "n_literals": int(sum(len(c) for c in dnf)),
            "disjunct_support": [int(e.sum()) for e in exts],
            "disjunct_unique_coverage": unique,
            "max_jaccard_single_feature": round(max_jac, 4),
            "closest_single_feature": self.names_full[closest],
            "max_jaccard_previous_targets": round(max_tjac, 4),
        }
        if anchor is not None:
            stats["anchor_coverage"] = round(
                float(np.count_nonzero(T & self._col(anchor)) / nT), 4)
        return (dnf, T, stats), []

    def _accept(self, kind, dnf, T, stats, band, anchor, attempts):
        prefix = "Simple_Class_" if kind == SIMPLE else "Hard_Class_"
        idx = sum(t.kind == kind for t in self.targets) + 1
        stats["attempts"] = attempts
        # block-space indices -> full-space indices (what is stored)
        full_dnf = [[int(self.bidx[j]) for j in c] for c in dnf]
        t = Target(name=f"{prefix}{idx:02d}", kind=kind, dnf=full_dnf, prevalence_bin=band,
                   anchor=None if anchor is None else int(self.bidx[anchor]), stats=stats)
        self.targets.append(t)
        self._target_vecs.append(T)
        self._signatures.add(tuple(sorted(tuple(c) for c in dnf)))
        for c in dnf:
            for j in c:
                self.feature_use[j] += 1
        log.info("%s %s  [%d pos, %.1f%%, %d attempts]  ≡ %s", t.name, kind,
                 stats["n_positives"], 100 * stats["prevalence"], attempts,
                 dnf_to_dl(t.dnf, self.names_full))

    # ------------------------------------------------------------------ public
    def generate(self) -> list[Target]:
        cfg = self.cfg
        t0 = time.time()
        bins = list(cfg.prevalence_bins)

        order = (self._generate_hard, self._generate_simple) if cfg.hard_first \
            else (self._generate_simple, self._generate_hard)
        self.log["order"] = "hard_first" if cfg.hard_first else "simple_first"
        for step in order:
            step(bins)
        self.log["seconds"] = round(time.time() - t0, 2)
        return self.targets

    def _generate_simple(self, bins):
        """SIMPLE: disjunctions of atomic features."""
        for i in range(self.cfg.n_simple):
            self._fill_slot(SIMPLE, i, bins, self._try_simple)

    def _generate_hard(self, bins):
        """HARD: disjunctions of conjunctions. One pool of candidate conjunctions,
        shared by all bands (each band only uses the conjunctions that fit under
        its upper bound). The pool is sampled when this step starts, so it only
        contains features still within the reuse budget at that moment."""
        cfg = self.cfg
        self._pool_defs, self._pool_M = [], None
        if cfg.n_hard > 0:
            hi_max = max(self._band(tuple(b))[1] for b in bins)
            self._pool_defs, self._pool_M = self._hard_pool(hi_max)
            log.info("Hard pool: %d candidate conjunctions", len(self._pool_defs))
        self._pool_sup = (np.asarray(self._pool_M.sum(axis=0)).ravel()
                          if self._pool_defs else np.zeros(0))
        for i in range(cfg.n_hard):
            self._fill_slot(HARD, i, bins, self._try_hard)

    def _fill_slot(self, kind, i, bins, try_fn):
        """Generate the i-th target of `kind`. The assigned prevalence band is
        bins[i % len(bins)]; if no valid target exists there within the attempt
        budget, the other bands are tried, nearest first (band_fallback=True)."""
        k = i % len(bins)
        order = sorted(range(len(bins)), key=lambda b: (abs(b - k), b))
        entry = {"slot": i, "assigned_band": list(bins[k]), "tries": []}
        for b in order:
            band = tuple(bins[b])
            ok, fails = try_fn(band)
            entry["tries"].append({"band": list(band), "success": ok, "rejections": fails})
            if ok:
                self.targets[-1].stats["band_fallback"] = b != k
                break
        else:
            log.warning("Could not generate %s target #%d in any band: %s", kind, i + 1, entry["tries"])
        entry["success"] = any(t["success"] for t in entry["tries"])
        self.log[kind].append(entry)

    def _try_simple(self, band):
        cfg = self.cfg
        lo, hi = self._band(band)
        fails: dict[str, int] = {}
        if lo > hi:
            return False, {"empty band": 1}
        for attempt in range(1, cfg.max_attempts + 1):
            allowed = (self.feature_use < cfg.max_feature_reuse) & (self.support >= self.min_block)
            if allowed.sum() < cfg.simple_disjuncts[0]:
                fails["not enough admissible features"] = 1
                break
            anchor = None
            if self.rng.random() < cfg.anchor_probability:
                anchor, allowed = self._anchor(allowed, lo)
            chosen = self._grow(self.Xi, allowed, lo, hi, cfg.simple_disjuncts)
            if chosen is None:
                _count(fails, ["no admissible block"])
                continue
            res, why = self._prune_and_check([[j] for j in chosen], SIMPLE, lo, hi,
                                             cfg.simple_disjuncts[0], anchor)
            if res is None:
                _count(fails, why)
                continue
            self._accept(SIMPLE, res[0], res[1], res[2], band, anchor, attempt)
            return True, fails
        return False, fails

    def _try_hard(self, band):
        cfg = self.cfg
        lo, hi = self._band(band)
        defs, M = self._pool_defs, self._pool_M
        fails: dict[str, int] = {}
        for attempt in range(1, cfg.max_attempts + 1):
            allowed = np.array([self._reusable(d) for d in defs], dtype=bool)
            if defs:
                allowed &= self._pool_sup <= hi
            if lo > hi or allowed.sum() < cfg.hard_disjuncts[0]:
                # fail fast: not enough admissible conjunctions for this band
                fails["pool too small for band"] = 1
                break
            chosen = self._grow(M, allowed, lo, hi, cfg.hard_disjuncts)
            if chosen is None:
                _count(fails, ["no admissible block"])
                continue
            res, why = self._prune_and_check([defs[j] for j in chosen], HARD, lo, hi,
                                             cfg.hard_disjuncts[0], None)
            if res is None:
                _count(fails, why)
                continue
            self._accept(HARD, res[0], res[1], res[2], band, None, attempt)
            return True, fails
        return False, fails

    def _anchor(self, allowed: np.ndarray, lo: int) -> tuple[int | None, np.ndarray]:
        """Pick a parent feature P and restrict the candidate disjuncts to its
        extensional sub-concepts: |F ∩ P| >= containment * |F| and |F| <= (1-γ)|P|.
        P must be large enough to host a target (|P| >= lo) and have at least
        k_min admissible sub-concepts; otherwise anchoring is skipped."""
        cfg = self.cfg
        parents = np.flatnonzero(self.support >= lo)
        if len(parents) == 0:
            return None, allowed
        for P in self.rng.permutation(parents)[:20]:
            inter = self._intersections(self._col(int(P)))
            sub = (inter >= cfg.anchor_containment * self.support) & \
                  (self.support <= (1 - cfg.min_restriction) * self.support[P])
            sub &= allowed
            sub[P] = False
            if sub.sum() >= cfg.simple_disjuncts[0]:
                return int(P), sub
        return None, allowed


def _count(fails: dict, reasons: list[str]) -> None:
    """Aggregate rejection reasons (reported in targets.json -> generation_log)."""
    for w in reasons:
        key = "≈ single feature" if w.startswith("≈") else w
        fails[key] = fails.get(key, 0) + 1


# =============================================================================
# Serialisation
# =============================================================================


def save_targets(out_dir: Path, *, dataset: str, targets: list[Target], vocabulary: list[Feature],
                 X: sp.spmatrix, cfg: TargetGenerationConfig, encoding_info: dict,
                 individuals_fingerprint: str, gen_log: dict) -> None:
    """Write
      * targets.json        -- definitions (by feature name AND IRI), statistics, config;
      * labels.npz          -- Y (N x T, uint8), names, kinds, individuals fingerprint;
      * targets.ofn         -- OWL 2 Functional Syntax ontology with the target classes
                               (EquivalentClasses axioms), for reasoners / Protégé;
      * targets_summary.csv -- one row per target: definition, #positives,
                               #negatives, prevalence, size (for a quick look).
    `vocabulary` and `X` are the FULL feature list / matrix of the encoding;
    only the features used by some target are stored in targets.json
    (the full list can contain ~10^5 classes).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in vocabulary]
    sup = np.asarray(sp.csc_matrix(X).sum(axis=0)).ravel()
    Y = np.zeros((X.shape[0], len(targets)), dtype=np.uint8)
    for k, t in enumerate(targets):
        Y[:, k] = dnf_extension(X, t.dnf)
    used = sorted({i for t in targets for c in t.dnf for i in c})

    doc = {
        "format_version": 2,
        "generator": "MBM.targets.TargetGenerator (v2, coverage-guided irredundant DNF)",
        "dataset": dataset,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_individuals": int(X.shape[0]),
        "individuals_fingerprint": individuals_fingerprint,
        "config": cfg.to_dict(),
        "encoding": encoding_info,
        # features appearing in some target definition (index = column of the
        # full encoding in data/cache/<dataset>/, plus kind/IRI for robustness)
        "features_used": [{"index": int(i), **asdict(vocabulary[i]), "support": int(sup[i])}
                          for i in used],
        "targets": [
            {
                "name": t.name,
                "kind": t.kind,
                "dl": dnf_to_dl(t.dnf, names),
                "dnf": [[names[i] for i in c] for c in t.dnf],
                "dnf_idx": t.dnf,
                "dnf_iri": [[{"kind": vocabulary[i].kind, "iri": vocabulary[i].iri} for i in c]
                            for c in t.dnf],
                "prevalence_bin": list(t.prevalence_bin),
                "anchor": None if t.anchor is None else names[t.anchor],
                "stats": t.stats,
            }
            for t in targets
        ],
        "generation_log": gen_log,
    }
    with open(out_dir / "targets.json", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    np.savez_compressed(
        out_dir / "labels.npz",
        Y=Y,
        names=np.array([t.name for t in targets]),
        kinds=np.array([t.kind for t in targets]),
        individuals_fingerprint=np.array(individuals_fingerprint),
    )
    (out_dir / "targets.ofn").write_text(_to_ofn(dataset, targets, vocabulary), encoding="utf-8")
    summary_rows(doc, out_dir / "targets_summary.csv")


def summary_rows(doc: dict, csv_path: Path | None = None) -> list[dict]:
    """One row per target: what you want to look at before running the models."""
    import csv

    N = doc["n_individuals"]
    rows = []
    for t in doc["targets"]:
        st = t["stats"]
        rows.append({
            "name": t["name"],
            "kind": t["kind"],
            "positives": st["n_positives"],
            "negatives": N - st["n_positives"],
            "prevalence": st["prevalence"],
            "band": "-".join(f"{b:.2f}" for b in t["prevalence_bin"]),
            "band_fallback": st.get("band_fallback", False),
            "n_disjuncts": st["n_disjuncts"],
            "n_literals": st["n_literals"],
            "closest_feature": st["closest_single_feature"],
            "jaccard_closest": st["max_jaccard_single_feature"],
            "anchor": t["anchor"] or "",
            "definition": t["dl"],
        })
    if csv_path is not None and rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def _to_ofn(dataset: str, targets: list[Target], vocabulary: list[Feature]) -> str:
    base = f"http://www.example.org/{dataset}/targets#"
    lines = [
        "Prefix(owl:=<http://www.w3.org/2002/07/owl#>)",
        "Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)",
        f"Prefix(:=<{base}>)",
        f"Ontology(<{base[:-1]}>",
        "Declaration(Class(:Target))",
    ]
    for t in targets:
        conj = []
        for c in t.dnf:
            lits = [vocabulary[i].ofn() for i in c]
            conj.append(lits[0] if len(lits) == 1 else f"ObjectIntersectionOf({' '.join(lits)})")
        expr = conj[0] if len(conj) == 1 else f"ObjectUnionOf({' '.join(conj)})"
        lines += [
            f"Declaration(Class(:{t.name}))",
            f"SubClassOf(:{t.name} :Target)",
            f"EquivalentClasses(:{t.name} {expr})",
        ]
    lines.append(")")
    return "\n".join(lines) + "\n"


@dataclass
class LoadedTargets:
    names: list[str]
    kinds: list[str]
    Y: np.ndarray
    definitions: list[dict]
    features_used: list[dict]
    meta: dict


def load_targets(target_dir: Path) -> LoadedTargets:
    with open(target_dir / "targets.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    z = np.load(target_dir / "labels.npz")
    return LoadedTargets(
        names=[str(s) for s in z["names"]],
        kinds=[str(s) for s in z["kinds"]],
        Y=z["Y"],
        definitions=meta["targets"],
        features_used=meta["features_used"],
        meta=meta,
    )
