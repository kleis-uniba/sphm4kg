"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Unsupervised feature selection on the Boolean encoding (NEW module).

WHAT CHANGED W.R.T. THE CONFERENCE CODE
--------------------------------------
The old `train_evaluate.py` applied `VarianceThreshold(threshold=0.1)` to the
dense matrix of ALL features. For a Bernoulli feature the variance is f(1-f),
so the filter keeps only features with frequency f in (0.113, 0.887). This:

* is computed on a dense N x D matrix (infeasible on JDSet);
* keeps duplicated columns (e.g. two equivalent classes, or C and ∃p.⊤ when
  every C has a p-filler): duplicated columns double count the same evidence in
  Naive Bayes and violate even more its independence assumption;
* on large KGs it keeps very few features (only very frequent classes),
  so the vocabulary available to models and axioms is tiny.

Here the selection is a documented sequence of steps, executed on the sparse
matrix, with two presets:

* ``legacy``: the conference behaviour (variance > 0.1, no de-duplication,
  all feature kinds) for comparability;
* ``jdset`` (default for the new experiments): support / frequency filters,
  removal of duplicated columns, then the ``max_features`` features with the
  largest variance.

The selection is UNSUPERVISED (labels are never used), so it can be applied
once on the whole dataset before cross-validation without label leakage.
The selection is applied by train_evaluate.py only (it is part of the model
pipeline): the targets are generated over the FULL set of features, so the
variable reduction can be changed without regenerating the learning problems.
train_evaluate.py logs, and stores in folds.csv, how many literals of each
target definition survive the reduction.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.sparse as sp

from .kg_data import CLASS, SOME, SOME_DATA, SOME_INV, KGDataset

log = logging.getLogger(__name__)


@dataclass
class FeatureSelectionConfig:
    kinds: tuple[str, ...] = (CLASS, SOME)
    min_support: int = 10             # min. number of individuals per feature
    min_frequency: float = 0.0        # min. fraction of individuals
    max_frequency: float = 0.99       # drop (almost) universal features (≈ owl:Thing)
    deduplicate: bool = True          # drop columns identical to another one
    variance_threshold: float | None = None   # keep f(1-f) > threshold (legacy: 0.1)
    max_features: int | None = 256    # keep the top-k by variance (ties: by name)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kinds"] = list(self.kinds)
        return d


PRESETS: dict[str, FeatureSelectionConfig] = {
    # Conference setting: VarianceThreshold(0.1) on all features.
    "legacy": FeatureSelectionConfig(
        kinds=(CLASS, SOME, SOME_INV, SOME_DATA),
        min_support=1,
        min_frequency=0.0,
        max_frequency=1.0,
        deduplicate=False,
        variance_threshold=0.1,
        max_features=None,
    ),
    # New default for the JDSet experiments.
    "jdset": FeatureSelectionConfig(),
}


@dataclass
class FeatureSelection:
    indices: np.ndarray                         # selected columns of KGDataset.X
    config: dict
    report: dict                                # counts after each step
    aliases: dict[int, list[int]] = field(default_factory=dict)  # kept -> dropped duplicates


def select_features(ds: KGDataset, cfg: FeatureSelectionConfig) -> FeatureSelection:
    X = ds.X.tocsc()
    N = X.shape[0]
    sup = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    freq = sup / max(N, 1)
    report = {"all": int(X.shape[1])}

    # 1. feature kinds
    keep = np.array([f.kind in cfg.kinds for f in ds.features], dtype=bool)
    report["kinds"] = int(keep.sum())

    # 2. support / frequency ("valid features" in Table 1 of the paper)
    keep &= sup >= max(cfg.min_support, 1)
    keep &= freq >= cfg.min_frequency
    keep &= freq <= cfg.max_frequency
    report["support"] = int(keep.sum())

    # 3. de-duplication of identical columns (keep: classes first, then by name)
    aliases: dict[int, list[int]] = {}
    if cfg.deduplicate:
        kind_rank = {CLASS: 0, SOME: 1, SOME_INV: 2, SOME_DATA: 3}
        order = sorted(np.flatnonzero(keep),
                       key=lambda j: (kind_rank[ds.features[j].kind], ds.features[j].name))
        by_hash: dict[bytes, int] = {}
        for j in order:
            col = X.indices[X.indptr[j]:X.indptr[j + 1]]
            h = hashlib.blake2b(np.sort(col).tobytes(), digest_size=16).digest()
            if h in by_hash:
                keep[j] = False
                aliases.setdefault(by_hash[h], []).append(int(j))
            else:
                by_hash[h] = j
        report["deduplicated"] = int(keep.sum())

    # 4. variance threshold (legacy behaviour: strictly greater, as sklearn)
    var = freq * (1.0 - freq)
    if cfg.variance_threshold is not None:
        keep &= var > cfg.variance_threshold
        report["variance"] = int(keep.sum())

    # 5. top-k by variance
    idx = np.flatnonzero(keep)
    if cfg.max_features is not None and len(idx) > cfg.max_features:
        names = np.array([ds.features[j].name for j in idx])
        order = np.lexsort((names, -var[idx]))   # by -variance, then name
        idx = np.sort(idx[order[: cfg.max_features]])
        report["max_features"] = int(len(idx))

    report["selected"] = int(len(idx))
    if len(idx) == 0:
        raise ValueError(f"No feature survived the selection {cfg} (report: {report})")
    log.info("Feature selection: %s", report)
    aliases = {int(k): v for k, v in aliases.items() if k in set(idx.tolist())}
    return FeatureSelection(indices=idx, config=cfg.to_dict(), report=report, aliases=aliases)


def dense_matrix(ds: KGDataset, sel: FeatureSelection) -> np.ndarray:
    """Dense uint8 matrix of the selected features (the models' input).
    With D <= a few hundred features this is small (N * D bytes)."""
    return np.asarray(ds.X[:, sel.indices].toarray(), dtype=np.uint8)


def selected_csc(ds: KGDataset, sel: FeatureSelection) -> sp.csc_matrix:
    return ds.X[:, sel.indices].tocsc()
