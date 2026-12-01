"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

LogReg_PU: logistic regression corrected for positive-unlabelled training
labels (NEW, journal version). It is the fair baseline for the label-hiding
experiments (train_evaluate.py --label-hiding): it is NOT in the default model
list and runs only when requested, e.g.

    python3 src/train_evaluate.py --datasets arco_20 --label-hiding 0.5 \\
            --models MBNB HB_VB HB_EM HB_GD Tree LogReg LogReg_PU HLogReg

Method (Elkan & Noto, "Learning classifiers from only positive and unlabeled
data", KDD 2008). With labels "selected completely at random", a classifier g
trained to separate LABELLED from the rest estimates
    g(x) = P(s=1 | x) = c * P(y=1 | x),   c = P(s=1 | y=1)
(c = share of positives that carry a label). Hence P(y=1 | x) = g(x) / c.
Estimating c uses only the training fold:
  1. fit g on a stratified `holdout`-complement of the training fold (80%);
  2. c = mean of g(x) over the LABELLED positives of the held-out part (20%)
     (estimator e1 of Elkan & Noto);
  3. refit g on the whole training fold; predict P(y=1 | x) = min(g(x) / c, 1).
The classifier g is exactly the LogReg baseline (L1, saga, C = BASELINE_C).
The estimated c is stored in `c_` and saved per fold in folds.csv (column pu_c).
With complete labels the true c is 1 and the estimate is close to it.
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from .HB import l1_logistic_regression

log = logging.getLogger(__name__)


class LogRegPU(BaseEstimator, ClassifierMixin):
    def __init__(self, C: float = 1.0, max_iter: int = 200, holdout: float = 0.2,
                 random_state: int | None = None):
        self.C = C
        self.max_iter = max_iter
        self.holdout = holdout
        self.random_state = random_state

    def _g(self):
        return l1_logistic_regression(C=self.C, max_iter=self.max_iter,
                                      random_state=self.random_state)

    def fit(self, X, s):
        X = np.asarray(X)
        s = np.asarray(s).astype(int)
        self.classes_ = np.array([0, 1])
        # 1-2: estimate c on a held-out part of the TRAINING fold
        X_fit, X_ho, s_fit, s_ho = train_test_split(
            X, s, test_size=self.holdout, stratify=s, random_state=self.random_state)
        g = self._g().fit(X_fit, s_fit)
        labelled = s_ho == 1
        if labelled.sum() == 0:
            log.warning("LogReg_PU: no labelled positive in the held-out part, c = 1 (no correction)")
            c = 1.0
        else:
            c = float(g.predict_proba(X_ho[labelled])[:, 1].mean())
        self.c_ = float(np.clip(c, 1e-3, 1.0))
        # 3: final classifier on the whole training fold
        self.g_ = self._g().fit(X, s)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "g_")
        p1 = np.minimum(self.g_.predict_proba(np.asarray(X))[:, 1] / self.c_, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
