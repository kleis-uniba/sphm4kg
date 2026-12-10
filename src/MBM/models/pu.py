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
