"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Evaluation measures (NEW module).

The conference tables report precision, recall and F1 with
`average="weighted"` over the two classes, and AUC. Two remarks motivated
adding more measures (the legacy ones are still computed, with the same
arguments, under the *_w names, so the old tables can be reproduced):

* weighted recall over {0, 1} is mathematically identical to ACCURACY, and
  weighted P/F1 are dominated by the majority class. With the v1 targets
  (35-65% positives) this was tolerable; with the v2 targets (down to 5%
  positives) a trivial "always negative" classifier would get weighted
  F1 ≈ 0.93. The positive-class (binary) P/R/F1, the balanced accuracy, MCC
  and the area under the precision-recall curve (average precision) are
  therefore reported as well, and should be the main measures in the journal.
* for axioms (hard 0/1 predictions) ROC-AUC equals the balanced accuracy.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRICS = ["P", "R", "F1", "P_w", "R_w", "F1_w", "ACC", "BACC", "MCC", "AUC", "AP"]
LEGACY_METRICS = ["P_w", "R_w", "F1_w", "AUC"]  # order of the conference tables/pickles


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    score = y_pred if y_score is None else np.asarray(y_score, dtype=float)
    out = {
        # positive class
        "P": precision_score(y_true, y_pred, zero_division=0),
        "R": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        # legacy (identical calls to the conference train_evaluate.py)
        "P_w": precision_score(y_true, y_pred, labels=[1, 0], average="weighted", zero_division=1),
        "R_w": recall_score(y_true, y_pred, labels=[1, 0], average="weighted", zero_division=0),
        "F1_w": f1_score(y_true, y_pred, average="weighted", zero_division=1),
        "ACC": accuracy_score(y_true, y_pred),
        "BACC": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
    }
    if len(np.unique(y_true)) == 2:
        out["AUC"] = roc_auc_score(y_true, score)
        out["AP"] = average_precision_score(y_true, score)
    else:
        out["AUC"] = out["AP"] = float("nan")
    return {k: float(v) for k, v in out.items()}


SELECTION_SCORES = {
    "f1": lambda y, p: f1_score(y, p, zero_division=0),
    "accuracy": accuracy_score,       # conference behaviour
    "bacc": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
}
