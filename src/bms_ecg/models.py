"""Stage 7 - Classifiers and class-imbalance strategies."""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
# n_jobs for the estimators; override with the environment variable BMS_ECG_N_JOBS
# (e.g. set BMS_ECG_N_JOBS=1 in restricted environments that block multiprocessing pipes)
N_JOBS = int(os.environ.get("BMS_ECG_N_JOBS", "-1"))

MODEL_DESCRIPTIONS = {
    "MajorityClass": "Always predicts class N (shows why accuracy alone is misleading)",
    "LogisticRegression": "Multinomial logistic regression (balanced class weights, standardised features)",
    "LinearSVM": "Linear support vector machine (balanced class weights, standardised features)",
    "RandomForest": "Random forest, 400 trees, balanced_subsample class weights",
    "LightGBM": "Gradient-boosted decision trees, 600 trees, balanced class weights",
    "MLP": "Multi-layer perceptron (128-64 hidden units, early stopping, standardised features)",
    "Ensemble": "Soft-voting ensemble of LightGBM and the MLP (mean predicted probabilities)",
}


def class_counts(y: np.ndarray) -> Dict[int, int]:
    counts = np.bincount(np.asarray(y, dtype=int))
    return {int(i): int(c) for i, c in enumerate(counts) if c > 0}


def oversample_minority(X: np.ndarray, y: np.ndarray, min_ratio: float = 0.10,
                        seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Random over-sampling: duplicate minority beats up to min_ratio * majority count."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(np.asarray(y, dtype=int))
    target = int(round(min_ratio * counts.max()))
    extra: List[np.ndarray] = []
    for cls, cnt in enumerate(counts):
        if 0 < cnt < target:
            extra.append(rng.choice(np.flatnonzero(y == cls), size=target - cnt, replace=True))
    if not extra:
        return X, y
    idx = np.concatenate(extra)
    return np.concatenate([X, X[idx]], axis=0), np.concatenate([y, y[idx]])


def build_model(name: str, seed: int = SEED):
    """Return an unfitted scikit-learn compatible classifier for the given name."""
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)),
        ])
    if name == "LinearSVM":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(class_weight="balanced", dual="auto", max_iter=10000, random_state=seed)),
        ])
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=N_JOBS, random_state=seed)
    if name == "RandomForest_unweighted":
        return RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight=None,
            n_jobs=N_JOBS, random_state=seed)
    if name == "RandomForest_oversampled":
        return RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight=None,
            n_jobs=N_JOBS, random_state=seed)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
            n_jobs=N_JOBS, random_state=seed, verbosity=-1)
    if name == "MLP":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=512,
                                  max_iter=80, early_stopping=True, n_iter_no_change=8,
                                  random_state=seed)),
        ])
    if name == "Ensemble":
        return VotingClassifier(
            estimators=[("lgbm", build_model("LightGBM", seed)), ("mlp", build_model("MLP", seed))],
            voting="soft", n_jobs=1)
    raise ValueError(f"unknown model {name!r}")


def feature_importances(model, feature_names: List[str]) -> Dict[str, float]:
    """Extract feature importances from a fitted model (tree models) if available."""
    est = model
    if hasattr(model, "named_steps"):
        est = list(model.named_steps.values())[-1]
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        return {}
    order = np.argsort(imp)[::-1]
    return {feature_names[i]: float(imp[i]) for i in order}
