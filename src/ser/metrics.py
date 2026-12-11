"""WA / UA / macro-F1 for CREMA-D (stage 1, T1.7).

* WA (weighted accuracy)  = overall accuracy, dominated by frequent classes
* UA (unweighted accuracy)= mean per-class recall (macro recall)
* macro-F1                = mean per-class F1

CREMA-D is only mildly imbalanced (five classes 1271, NEU 1087), so WA and UA
stay close -- unlike IEMOCAP, where neutral is ~48% of the data.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

__all__ = ["confusion_matrix", "wa_ua", "macro_f1", "metrics_from_predictions"]

CLASSES: Sequence[str] = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
N_CLASSES = len(CLASSES)


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = N_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= n_classes):
        raise ValueError("labels out of range")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def wa_ua(cm: np.ndarray) -> Dict[str, float]:
    """Overall accuracy and macro recall from a confusion matrix."""
    total = int(cm.sum())
    if total == 0:
        raise ValueError("empty confusion matrix")
    diag = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    wa = float(diag.sum() / total)
    present = support > 0
    ua = float((diag[present] / support[present]).mean())
    return {"wa": wa, "ua": ua}


def macro_f1(cm: np.ndarray) -> float:
    diag = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(diag, predicted, out=np.zeros_like(diag), where=predicted > 0)
    recall = np.divide(diag, support, out=np.zeros_like(diag), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(diag), where=denom > 0)
    present = support > 0
    return float(f1[present].mean())


def per_class_rates(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-class precision / recall / f1 / support, in class order."""
    cm = np.asarray(cm)
    diag = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(diag, predicted, out=np.zeros_like(diag), where=predicted > 0)
    recall = np.divide(diag, support, out=np.zeros_like(diag), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(diag), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def metrics_from_predictions(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = N_CLASSES) -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    out = wa_ua(cm)
    out["f1"] = macro_f1(cm)
    out["score"] = out["wa"] + out["ua"]  # model selection criterion (paper 4.2)
    out["n"] = int(cm.sum())
    return out
