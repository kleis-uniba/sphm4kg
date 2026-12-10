from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class RipperClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, k: int = 2, prune_size: float = 0.33, max_rules: int | None = None,
                 max_rule_conds: int | None = None, random_state: int | None = None):
        self.k = k
        self.prune_size = prune_size
        self.max_rules = max_rules
        self.max_rule_conds = max_rule_conds
        self.random_state = random_state

    @staticmethod
    def _frame(X):
        X = np.asarray(X)
        return pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])

    def fit(self, X, y):
        import wittgenstein as lw

        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = np.asarray(X).shape[1]
        self.model_ = lw.RIPPER(k=self.k, prune_size=self.prune_size, max_rules=self.max_rules,
                                max_rule_conds=self.max_rule_conds, random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(self._frame(X), y, pos_class=1)
        # rules as lists of (feature index, required value)
        self.rules_ = [[(int(c.feature[1:]), int(c.val)) for c in r.conds]
                       for r in self.model_.ruleset_.rules]
        return self

    def predict(self, X):
        check_is_fitted(self, "rules_")
        X = np.asarray(X)
        out = np.zeros(X.shape[0], dtype=bool)
        for rule in self.rules_:
            sat = np.ones(X.shape[0], dtype=bool)
            for j, v in rule:
                sat &= X[:, j] == v
            out |= sat
        return out.astype(int)

    def predict_proba(self, X):
        check_is_fitted(self, "rules_")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.asarray(self.model_.predict_proba(self._frame(X)), dtype=float)
        return p

    def describe(self, feature_names) -> dict:
        """Rule set in DL-like notation (¬F for F = 0 conditions) and its size."""
        def lit(j, v):
            return feature_names[j] if v == 1 else f"¬{feature_names[j]}"
        parts = [" ⊓ ".join(lit(j, v) for j, v in r) for r in self.rules_]
        parts = [p if len(r) == 1 else f"({p})" for p, r in zip(parts, self.rules_)]
        return {
            "rule": " ⊔ ".join(parts) if parts else "⊥",
            "rule_n_rules": len(self.rules_),
            "rule_n_conditions": int(sum(len(r) for r in self.rules_)),
            "rule_n_negated": int(sum(v == 0 for r in self.rules_ for _, v in r)),
        }
