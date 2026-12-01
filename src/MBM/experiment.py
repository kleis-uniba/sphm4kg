"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Cross-validated training / evaluation of one target (NEW module).

This is the body of the old train_evaluate.py loop, rewritten as a pure
function so that targets can be run in parallel (joblib) and checkpointed.
Differences w.r.t. the conference loop (each one is commented in the code):

1. The models are cloned per FOLD (the old code cloned them per target and
   re-fitted the same object across folds; harmless for sklearn estimators but
   fragile).
2. Axioms are evaluated on the feature matrix (MBM/dnf.py) instead of via
   Owlready2 `instances()` -- identical result, orders of magnitude faster.
3. The (θ_μ, θ_p) grid is selected on the TRAINING fold, as before, but with a
   configurable criterion (default F1 of the positive class; the conference
   code used accuracy, which favours the empty axiom on imbalanced targets).
   BUG FIX: the old selection started from best_score = 0 and kept
   best_params = None if every grid point scored 0, crashing on **None.
4. Every fold is recorded (long format), with fit time, chosen thresholds and
   the extracted axiom, so that statistical tests and the qualitative axiom
   analysis can be redone without re-running the experiments.
"""

from __future__ import annotations

import logging
import time
from itertools import product

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from .axioms import shorten_dnf
from .dnf import dnf_extension, dnf_to_dl
from .incompleteness import hide_labels
from .metrics import SELECTION_SCORES, classification_metrics
from .model_zoo import AXIOM_MODELS

# θ_p: minimum probability of a feature to enter a cluster's conjunction.
log = logging.getLogger("experiment")

THETA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# θ_μ: minimum mixing weight of a cluster to enter the disjunctive axiom.
# [journal refactoring] Extended below 0.1. With the conference grid
# (0.1 ... 0.9) the smallest value 0.1 was selected in 88-99% of the folds for
# every HB model on ArCo-20: the optimum lay below the grid, and every cluster
# with less than 10% of the positives was always left out of the axiom. This
# matters more now that HB_VB chooses up to K_max = 10 components (smaller
# clusters). The values are still selected on the training folds only.
THETA_MU_GRID = [0.01, 0.02, 0.05] + THETA_GRID


def _rule_predictions(model, model_name, X_bool, params):
    dnf = model.extract_rule_dnf(**params)
    return dnf, dnf_extension(X_bool, dnf)


def _effective_components(model, threshold: float = 0.01) -> dict:
    """Number of mixture components actually used (weight > 1%) by the VB
    mixtures, which choose it themselves (see MBM/model_zoo.py):
    k_eff_pos / k_eff_neg for HB_VB (mixtures of y=1 and y=0), k_eff_all for
    HLogReg (one mixture on all the individuals)."""
    from .models.HB import BernoulliMixtureVB, HierachicalBernoulliMixture, TwoTierMixture

    est = getattr(model, "best_estimator_", model)  # unwrap GridSearchCV (--tune-baselines)
    if isinstance(est, HierachicalBernoulliMixture) and isinstance(est.model_1_, BernoulliMixtureVB):
        return {"k_eff_pos": est.model_1_.effective_components(threshold),
                "k_eff_neg": est.model_0_.effective_components(threshold)}
    if isinstance(est, TwoTierMixture) and isinstance(est.model_1_, BernoulliMixtureVB):
        return {"k_eff_all": est.model_1_.effective_components(threshold)}
    return {}


def _select_thresholds(model, model_name, X_tr_bool, y_tr, criterion):
    score_fn = SELECTION_SCORES[criterion]
    if model_name == "MBNB":
        grid = [{"theta_classes": t} for t in THETA_GRID]
    else:
        # θ_p outer (ascending, as in the conference code); θ_μ inner in
        # DESCENDING order: with the strict '>' below the first best wins, so on
        # ties the highest θ_μ, i.e. the axiom with fewer clusters, is kept
        grid = [{"theta_classes": a, "theta_clusters": b}
                for a, b in product(THETA_GRID, sorted(THETA_MU_GRID, reverse=True))]
    best, best_score, cache = grid[0], -np.inf, {}
    for params in grid:
        dnf = model.extract_rule_dnf(**params)
        key = tuple(tuple(c) for c in dnf)           # many grid points give the same axiom
        if key not in cache:
            cache[key] = score_fn(y_tr, dnf_extension(X_tr_bool, dnf))
        if cache[key] > best_score:                  # strict '>' as before: first best wins
            best, best_score = params, cache[key]
    return best, float(best_score)


def evaluate_target(*, target_name: str, target_kind: str, y: np.ndarray, X: np.ndarray,
                    feature_names: list[str], models: dict, n_splits: int, seed: int,
                    selection_criterion: str = "f1", torch_threads: int | None = None,
                    extra: dict | None = None, log_level: str = "INFO",
                    log_file: str | None = None, label_hiding: float = 0.0,
                    implications=None) -> list[dict]:
    """Run stratified k-fold CV of every model on one target. Returns rows.

    Progress is logged per model and fold. With --n-jobs > 1 this function runs
    in a separate worker process, which does not inherit the logging setup of
    the main process: it is configured here (same format, same log file)."""
    _worker_logging(log_level, log_file)
    tag = f"[{(extra or {}).get('dataset', '')}] {target_name}"
    t_target = time.time()
    log.info("%s: started (%d individuals, %d features, %d positives)",
             tag, X.shape[0], X.shape[1], int(np.asarray(y).sum()))
    if torch_threads:
        try:
            import torch

            torch.set_num_threads(torch_threads)
        except ImportError:
            pass

    X = np.ascontiguousarray(X)
    X_bool = X.astype(bool)
    y = np.asarray(y).astype(int)
    base = {"target": target_name, "kind": target_kind, "n_pos": int(y.sum()),
            "prevalence": float(y.mean()), **(extra or {})}
    rows = []
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y))  # identical folds for every model (paired tests)

    # Training labels. With label_hiding = 0 (default) they are exactly y[tr],
    # i.e. the behaviour of the runs made before this option existed.
    # With label_hiding = ρ > 0 (positive-unlabelled setting, see
    # MBM/incompleteness.py): each positive TRAINING label is hidden (set to 0)
    # with probability ρ; the test labels stay complete. The mask depends only on
    # (seed, target, fold), so every model sees the same hidden labels.
    y_train = []
    for fold, (tr, te) in enumerate(folds):
        if label_hiding > 0:
            y_tr, _ = hide_labels(y[tr], label_hiding, seed=_fold_seed(seed, target_name, fold))
        else:
            y_tr = y[tr]
        y_train.append(y_tr)
    if label_hiding > 0:
        log.info("%s: label hiding ρ=%g -> labelled positives per training fold: %s (of %s)", tag,
                 label_hiding, [int(v.sum()) for v in y_train], [int(y[tr].sum()) for tr, _ in folds])

    for model_name, proto in models.items():
        for fold, (tr, te) in enumerate(folds):
            model = clone(proto)
            t0 = time.time()
            y_tr = y_train[fold]
            model.fit(X[tr], y_tr)
            fit_s = time.time() - t0
            proba = model.predict_proba(X[te])[:, 1]
            pred = model.predict(X[te])
            row = {**base, "model": model_name, "mode": "prob", "fold": fold,
                   "fit_seconds": round(fit_s, 3),
                   **({"label_hiding": label_hiding, "n_pos_train_labelled": int(y_tr.sum())}
                      if label_hiding > 0 else {}),
                   **classification_metrics(y[te], pred, proba)}
            # AUC on hard labels: what the conference code reported in the
            # "Rule" rows of the baselines (kept for the legacy pickle)
            row["AUC_labels"] = classification_metrics(y[te], pred)["AUC"]
            row.update(_effective_components(model))
            if hasattr(model, "c_"):  # LogReg_PU: estimated share of labelled positives
                row["pu_c"] = round(float(model.c_), 4)
            if hasattr(model, "describe"):  # RIPPER: the learnt rule set and its size
                row.update(model.describe(feature_names))
            rows.append(row)
            msg = (f"{tag} | {model_name:7s} fold {fold + 1}/{len(folds)} | fit {fit_s:7.1f}s | "
                   f"prob F1 {row['F1']:.3f} AP {row['AP']:.3f}")

            if model_name in AXIOM_MODELS:
                t0 = time.time()
                params, train_score = _select_thresholds(model, model_name, X_bool[tr], y_tr,
                                                         selection_criterion)
                dnf, y_rule = _rule_predictions(model, model_name, X_bool[te], params)
                rows.append({
                    **base, "model": model_name, "mode": "axiom", "fold": fold,
                    **({"label_hiding": label_hiding, "n_pos_train_labelled": int(y_tr.sum())}
                       if label_hiding > 0 else {}),
                    "fit_seconds": round(time.time() - t0, 3),
                    **classification_metrics(y[te], y_rule),
                    "theta_p": params.get("theta_classes"),
                    "theta_mu": params.get("theta_clusters"),
                    "selection_score_train": train_score,
                    "axiom": dnf_to_dl(dnf, feature_names),
                    "axiom_n_disjuncts": sum(1 for c in dnf if c),
                    "axiom_n_literals": int(sum(len(c) for c in dnf)),
                })
                if implications is not None:
                    # [journal] TBox-based shortening (MBM/axioms.py): same
                    # extension on closed data, so the metrics above also hold
                    # for it; axiom_short_same_ext checks it on the test fold.
                    short = shorten_dnf(dnf, implications)
                    rows[-1].update({
                        "axiom_short": dnf_to_dl(short, feature_names),
                        "axiom_short_n_disjuncts": len(short),
                        "axiom_short_n_literals": int(sum(len(c) for c in short)),
                        "axiom_short_same_ext": bool(np.array_equal(
                            dnf_extension(X_bool[te], short), np.asarray(y_rule).astype(bool))),
                    })
                msg += f" | axiom F1 {rows[-1]['F1']:.3f} ({rows[-1]['fit_seconds']:.1f}s)"
            log.info(msg)
    log.info("%s: finished in %.0fs", tag, time.time() - t_target)
    return rows


def _fold_seed(seed: int, target_name: str, fold: int) -> int:
    """Deterministic seed for (target, fold), independent of the model order."""
    import zlib

    return (int(seed) * 1_000_003 + zlib.crc32(target_name.encode()) * 101 + fold) % (2**32)


def _worker_logging(level: str, log_file: str | None) -> None:
    """Configure logging in a joblib worker (no-op in the main process)."""
    import logging
    import sys

    root = logging.getLogger()
    if root.handlers:
        return
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(getattr(logging, level.upper()))
