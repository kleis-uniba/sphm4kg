"""
University of Bari Aldo Moro

@author: Nicola Fanizzi, Ivan Diliso
"""

import numpy as np
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

# [journal refactoring] `from owlready2 import *` replaced by a lazy import in
# `extract_rule`: the model itself does not depend on Owlready2 any more.


class MBNB(BaseEstimator, ClassifierMixin):
    """Multivariate Bernoulli Naive Bayes (paper, Sect. 3).

    [journal refactoring]
    * `alpha`: optional Laplace/Beta(alpha, alpha) smoothing of the MLE
      p_bi = (N_bi + alpha) / (N_b + 2 alpha). Default 0.0 = conference
      behaviour (plain MLE, then clipping in [1e-10, 1 - 1e-10]).
    * predict_proba is computed in log-space (see below).
    * `extract_rule_dnf` returns the axiom as feature indices, so that it can be
      evaluated on the feature matrix (MBM/dnf.py) instead of Owlready2 objects.
    * the training matrix is no longer stored in `self.X_` (memory on JDSet).
    """

    def __init__(self, alpha: float = 0.0):
        self.alpha = alpha

    def fit(self, X: np.array, y: np.array):
        """Train the MBNB model

        Args:
            X (np.array): Input training data (NxK)
            y (np.array): Ground truth (Nx1)
        """

        X, y = check_X_y(X, y)
        unique, counts = np.unique(y, return_counts=True)
        unique = list(unique)

        c0 = counts[unique.index(0)]
        c1 = counts[unique.index(1)]

        self.classes_ = np.array([0, 1])
        self.n_classes_ = len(self.classes_)

        self.p_ = np.array(
            [
                (X[y == i].sum(axis=0) + self.alpha) / ((y == i).sum() + 2 * self.alpha)
                for i in range(self.n_classes_)
            ]
        )

        self.priors_ = [c0 / (c1 + c0), c1 / (c1 + c0)]

        return self

    def extract_rule_dnf(self, theta_classes: float = 0.5) -> list[list[int]]:
        """Conjunctive axiom C ⊑ ⊓_{i: p_1i > θ_p} F_i as a DNF with one disjunct
        (indices of the features). Same thresholding as `extract_rule`."""
        epsilon = 1e-10
        p = np.clip(self.p_, epsilon, 1 - epsilon)
        return [np.flatnonzero(p[1] > theta_classes).tolist()]

    def extract_rule(self, classes: list, theta_classes: float = 0.5):
        """Extrac the conjunctive deterministc axiom from the model

        Args:
            classes (list): List of feature names (as owlready2 class objects)
            theta_classes (float, optional): Threshold for inclusion of a feature in the axiom. Defaults to 0.5.

        Returns:
            And: Conjunctive axiom
        """

        from owlready2 import And

        epsilon = 1e-10
        p = np.clip(self.p_, epsilon, 1 - epsilon)

        mask = p[1] > theta_classes
        owl_selected_classes = [
            cls for cls, isselected in zip(classes, mask) if isselected
        ]
        rule = And(owl_selected_classes)

        return rule


    def predict_proba(self, X: np.array) -> np.array:
        """Prediction probabilities on the two classes

        Args:
            X (np.array): Input data (NxK)

        Returns:
            np.array: Probability on the binary classes (Nx2)
        """
        check_is_fitted(self)
        X = check_array(X)

        epsilon = 1e-10
        p = np.clip(self.p_, epsilon, 1 - epsilon)
        log_likelihoods = X.dot(np.log(p).T) + (1 - X).dot(np.log(1 - p).T)
        # [journal refactoring] BUG FIX: the old code computed
        #   priors * exp(log_likelihoods) / sum(...)
        # With D features the log-likelihoods are O(-D): for a few hundred
        # features exp() underflows to 0 for both classes and 0/0 = NaN.
        # Normalising in log-space (log-sum-exp) is mathematically identical.
        log_joint = log_likelihoods + np.log(self.priors_)
        return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))

    def predict(self, X: np.array) -> np.array:
        """Prediction on the true class

        Args:
            X (np.array): Input data (NxK)

        Returns:
            np.array: Predicted class (Nx1)
        """
        check_is_fitted(self)
        X = check_array(X)

        res = self.predict_proba(X)

        return res.argmax(axis=1)
