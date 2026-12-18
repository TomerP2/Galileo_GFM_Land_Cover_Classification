"""Scores of predicted label blocks against the reference, on labelled cells only (the model evaluation suite).

Classes are the merged classes 1-7; cells with reference 0 ("Not sure") are left out. Macro F1 averages the
classes present in the reference, so a class absent from an evaluation set does not count as F1 = 0.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tomer_peled_mgi_thesis.classes import CLASS_NAMES

CLASSES = np.arange(1, len(CLASS_NAMES) + 1)


def labelled_cells(truth: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten reference and predicted blocks to the labelled cells (reference > 0).

    Args:
        truth: Reference classes, 0 = Not sure, any shape.
        pred: Predicted classes, same shape.

    Returns:
        `(y_true, y_pred)`, 1-D.

    Examples:
        >>> labelled_cells(np.array([[0, 2], [3, 3]]), np.array([[1, 2], [3, 1]]))
        (array([2, 3, 3]), array([2, 3, 1]))
    """
    keep = truth > 0
    return truth[keep], pred[keep]


def classification_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Overall accuracy and macro F1 (over the classes present in `y_true`) of labelled cells.

    Examples:
        >>> classification_scores(np.array([1, 1, 2, 2]), np.array([1, 1, 2, 1]))
        {'overall_accuracy': 0.75, 'macro_f1': 0.733...}
    """
    present = np.unique(y_true)
    return {"overall_accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))}


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Per merged class: reference and predicted cells, F1, precision and recall.

    Precision is the share of the cells predicted as a class that are that class; recall the share of the cells of
    a class that are found. Classes without predictions (or reference cells) get 0.

    Args:
        y_true: Reference classes 1-7 of labelled cells.
        y_pred: Predicted classes 1-7.

    Returns:
        One row per class (`CLASS_NAMES`).

    Examples:
        >>> float(per_class_table(np.array([1, 1, 2]), np.array([1, 2, 2])).loc["Bare", "recall"])
        0.5
    """
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame({
        "reference cells": cm.sum(1),
        "predicted cells": cm.sum(0),
        "F1": f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0),
        "precision": np.diag(cm) / np.maximum(cm.sum(0), 1),
        "recall": np.diag(cm) / np.maximum(cm.sum(1), 1),
    }, index=CLASS_NAMES)


def row_normalised_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Confusion matrix (rows = reference, columns = predicted) in % of each reference class; the diagonal is recall.

    Examples:
        >>> row_normalised_confusion(np.array([1, 1]), np.array([1, 2]))[0, :2].tolist()
        [50.0, 50.0]
    """
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)


def majority_class(train_truth: np.ndarray) -> int:
    """Most frequent class (1-7) among the labelled cells of the training sites: the majority-class baseline.

    Examples:
        >>> majority_class(np.array([[0, 3, 3], [2, 3, 0]]))
        3
    """
    return int(np.bincount(train_truth[train_truth > 0]).argmax())
