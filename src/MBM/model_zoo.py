"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Model definitions and hyper-parameters (NEW module; it replaces the model
block hard-coded in the old train_evaluate.py).

HYPER-PARAMETER PRESETS -- PLEASE READ
--------------------------------------
Because of the sklearn.clone bug described in MBM/models/HB.py, the hierarchical
models of the conference experiments did NOT use the hyper-parameters written in
the README / paper, but the class defaults of the bottom-tier mixtures. Two
presets are provided:

* ``effective`` (DEFAULT): the values that were ACTUALLY used to produce the
  published numbers, EXCEPT for the VB mixtures (HB_VB, HLogReg), which now
  choose their number of components (K_max = 10, alpha0 = 0.1, see below)
  instead of using a fixed K = 5.
* ``documented``: the values declared in the README table. WARNING: for HB_GD
  they mean Adam with lr=1e-4 for 200 full-batch steps starting from logits
  ~N(0, 0.1): the parameters barely move from 0.5, so HB_GD would be
  essentially untrained. Do not use without re-tuning.

Which preset to report in the journal is a decision for the authors (see
doc/REFACTORING_NOTES.md); the preset name is stored in run_config.json.
"""

from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from .models.HB import (
    BernoulliMixtureEM,
    BernoulliMixtureSGD,
    BernoulliMixtureVB,
    HierachicalBernoulliMixture,
    TwoTierMixture,
    l1_logistic_regression,
)
from .models.MBNB import MBNB
from .models.pu import LogRegPU
from .models.rules import RipperClassifier

N_COMP = 5        # HB_EM, HB_GD: fixed number of components (unchanged)

# [journal refactoring] Variational Bayes models (HB_VB and the VB mixture of
# HLogReg): the number of components is CHOSEN BY THE MODEL. `n_components` is
# only an upper bound K_max; the Dirichlet prior Dir(alpha0) with alpha0 < 1
# (here 1/K_max) favours sparse mixing weights, so the superfluous components
# get weight ≈ 0 (requires the prior fix in BernoulliMixtureVB._fit). The
# number of components actually used (weight > 1%) is stored per fold in
# folds.csv (k_eff_pos / k_eff_neg / k_eff_all).
VB_K_MAX = 10
VB_ALPHA0 = 1.0 / VB_K_MAX
# Restarts of the VB mixtures (best ELBO kept, no labels used). Reduced from
# 10 to 5 to halve the cost of the slowest model: on synthetic data a single
# start sometimes ends in a clearly worse optimum, 10 restarts were stable.
# Override with train_evaluate.py --vb-restarts. HB_EM / HB_GD: one start.
VB_N_INIT = 5
# Beta(c, d) prior on the Bernoulli parameters of the VB mixtures. The value
# inherited from sklearn-bayes, c = d = 0.01, is an almost improper U-shaped
# prior (close to Haldane's Beta(0, 0)); on ArCo-20 it went with VB merging
# disjuncts. The default is now the uniform Beta(1, 1) (Bayes-Laplace,
# equivalent to Laplace smoothing). Override with train_evaluate.py --vb-prior.
VB_BETA_PRIOR = 1.0

# Regularisation of the logistic-regression baselines (LogReg, HLogReg): the
# sklearn default C = 1.0, no tuning (no supervised tuning for any model). The
# conference value C = 0.01 made HLogReg predict only the negative class on
# 9/20 ArCo-20 targets.
BASELINE_C = 1.0

HB_PRESETS = {
    "effective": {
        "HB_VB": dict(n_init=VB_N_INIT, n_iter=100, tol=1e-3, alpha0=VB_ALPHA0,
                      c=VB_BETA_PRIOR, d=VB_BETA_PRIOR),
        "HB_EM": dict(max_iter=100, tol=1e-4),
        "HB_GD": dict(max_iter=1000, tol=1e-4, learning_rate=0.1, batch_size=128),
        "HLogReg": dict(n_init=VB_N_INIT, n_iter=100, tol=1e-3, alpha0=VB_ALPHA0,
                      c=VB_BETA_PRIOR, d=VB_BETA_PRIOR),
    },
    "documented": {
        "HB_VB": dict(n_init=VB_N_INIT, n_iter=200, tol=1e-3, alpha0=VB_ALPHA0,
                      c=VB_BETA_PRIOR, d=VB_BETA_PRIOR),
        "HB_EM": dict(max_iter=200, tol=1e-3),
        "HB_GD": dict(max_iter=200, tol=1e-3, learning_rate=1e-4, batch_size=None),  # None = full batch
        "HLogReg": dict(n_init=VB_N_INIT, n_iter=200, tol=1e-3, alpha0=VB_ALPHA0,
                      c=VB_BETA_PRIOR, d=VB_BETA_PRIOR),
    },
}

ALL_MODELS = ["MBNB", "HB_VB", "HB_EM", "HB_GD", "Tree", "LogReg", "HLogReg"]  # default run
# Extra baselines, run only when listed explicitly in --models (ablations):
#   LogReg_PU: LogReg corrected for positive-unlabelled labels (MBM/models/pu.py),
#              the fair baseline for the label-hiding experiments.
#   RIPPER:    rule learner (MBM/models/rules.py, wittgenstein defaults), an
#              interpretable baseline whose model is a DNF; its predictions ARE
#              its rules, so its "prob" rows are also its rule-set results.
EXTRA_MODELS = ["LogReg_PU", "RIPPER"]
AXIOM_MODELS = {"MBNB", "HB_VB", "HB_EM", "HB_GD"}  # models with extract_rule_dnf


def build_models(names, preset: str = "effective", seed: int = 42, n_rows: int | None = None,
                 tune_baselines: bool = False, vb_restarts: int | None = None,
                 vb_prior: float | None = None) -> dict:
    """Return {name: unfitted estimator}. Estimators are cloned for every fold.
    `vb_restarts` overrides n_init, `vb_prior` the Beta(c, d) prior (c = d) of
    the VB mixtures (HB_VB, HLogReg)."""
    hp = {k: dict(v) for k, v in HB_PRESETS[preset].items()}
    for k in ("HB_VB", "HLogReg"):
        if vb_restarts is not None:
            hp[k]["n_init"] = int(vb_restarts)
        if vb_prior is not None:
            hp[k]["c"] = hp[k]["d"] = float(vb_prior)
    if hp["HB_GD"].get("batch_size") is None:
        hp["HB_GD"]["batch_size"] = int(n_rows or 10**9)

    zoo = {
        "MBNB": lambda: MBNB(),
        "HB_VB": lambda: HierachicalBernoulliMixture(
            BernoulliMixtureVB, n_components=VB_K_MAX, bottom_tier_params=hp["HB_VB"], random_state=seed),
        "HB_EM": lambda: HierachicalBernoulliMixture(
            BernoulliMixtureEM, n_components=N_COMP, bottom_tier_params=hp["HB_EM"], random_state=seed),
        "HB_GD": lambda: HierachicalBernoulliMixture(
            BernoulliMixtureSGD, n_components=N_COMP, bottom_tier_params=hp["HB_GD"], random_state=seed),
        "Tree": lambda: DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=10, criterion="log_loss", random_state=seed),
        # multi_class="multinomial" removed: deprecated (sklearn 1.5) / removed (1.7),
        # and equivalent to the default for a binary target.
        "LogReg": lambda: l1_logistic_regression(C=BASELINE_C, max_iter=200, random_state=seed),
        "HLogReg": lambda: TwoTierMixture(
            BernoulliMixtureVB, n_components=VB_K_MAX, bottom_tier_params=hp["HLogReg"],
            C=BASELINE_C, random_state=seed),
    }
    models = {}
    zoo["LogReg_PU"] = lambda: LogRegPU(C=BASELINE_C, max_iter=200, holdout=0.2, random_state=seed)
    zoo["RIPPER"] = lambda: RipperClassifier(random_state=seed)
    for n in names:
        if n not in zoo:
            raise KeyError(f"unknown model {n}; available: {ALL_MODELS + EXTRA_MODELS}")
        models[n] = zoo[n]()

    if tune_baselines:
        # Optional, NOT in the conference setting: inner 3-fold CV on the training
        # folds for the regularisation of the (H)LogReg baselines; the tree depth is
        # kept at 3 for interpretability (as in the paper).
        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
        grid = {"C": [0.01, 0.1, 1.0, 10.0]}
        for n in ("LogReg", "HLogReg"):
            if n in models:
                models[n] = GridSearchCV(models[n], grid, scoring="f1", cv=inner, n_jobs=1)
    return models
