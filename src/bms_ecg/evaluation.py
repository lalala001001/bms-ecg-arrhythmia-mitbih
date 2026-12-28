"""Evaluation metrics helpers (detection + classification)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           class_names: List[str]) -> Dict:
    """Accuracy, macro-F1, kappa, per-class precision/recall/F1 and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion": cm.tolist(),
        "support": {name: int(s) for name, s in zip(class_names, support)},
    }


def detection_metrics(tp: int, fp: int, fn: int) -> Dict[str, float]:
    se = tp / (tp + fn) if (tp + fn) else 1.0
    pp = tp / (tp + fp) if (tp + fp) else 1.0
    f1 = 2 * se * pp / (se + pp) if (se + pp) else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "sensitivity": float(se), "positive_predictivity": float(pp), "f1": float(f1)}


def save_json(obj, path: Path | str) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_report(y_true, y_pred, class_names) -> str:
    return classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                 target_names=class_names, digits=4, zero_division=0)
