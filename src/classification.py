"""Calibrated 3-class EPA GHG Tier classification (Low / Moderate / Green Leader)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import (
    ALL_MODEL_FEATURES,
    CLASSIFICATION_TARGET,
    GHG_TIER_LABELS,
    RANDOM_STATE,
)
from src.features import assert_zero_leakage
from src.modeling import build_preprocessor

TIER_TO_INT: dict[str, int] = {label: idx for idx, label in enumerate(GHG_TIER_LABELS)}
INT_TO_TIER: dict[int, str] = dict(enumerate(GHG_TIER_LABELS))


def normalize_probabilities(y_prob: np.ndarray) -> np.ndarray:
    """Cast probabilities to float64 and enforce exact row-sum = 1.0 (fixes XGBoost float32 drift)."""
    probs = np.asarray(y_prob, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def split_temporal_classification(
    df: pd.DataFrame,
    target: str = CLASSIFICATION_TARGET,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, pd.Series, pd.DataFrame, np.ndarray]:
    """Split non-null ghg_tier rows strictly by temporal split_set (train <= 2023 vs test >= 2024).

    Returns:
        (X_train, y_train, groups_train, years_train, X_test, y_test)
    """
    assert_zero_leakage(ALL_MODEL_FEATURES)
    valid = df.dropna(subset=[target]).copy()
    valid = valid.loc[valid[target].isin(TIER_TO_INT)].copy()

    train_df = valid.loc[valid["split_set"] == "train"].reset_index(drop=True)
    test_df = valid.loc[valid["split_set"] == "test"].reset_index(drop=True)

    y_train = train_df[target].map(TIER_TO_INT).to_numpy(dtype=int)
    y_test = test_df[target].map(TIER_TO_INT).to_numpy(dtype=int)

    return (
        train_df[ALL_MODEL_FEATURES],
        y_train,
        train_df["base_model"].astype(str),
        train_df["year"].astype(int),
        test_df[ALL_MODEL_FEATURES],
        y_test,
    )


def build_classifier_pipeline(
    model_name: str,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a class-weighted preprocessing + classification Pipeline."""
    cfg = dict(params or {})

    if model_name == "logreg":
        estimator: Any = LogisticRegression(
            C=cfg.pop("C", 1.0),
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    elif model_name == "lightgbm":
        defaults: dict[str, Any] = {
            "n_estimators": 450,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        defaults.update(cfg)
        estimator = LGBMClassifier(**defaults)
    elif model_name == "xgboost":
        defaults = {
            "n_estimators": 450,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "tree_method": "hist",
            "eval_metric": "mlogloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        defaults.update(cfg)
        estimator = XGBClassifier(**defaults)
    elif model_name == "catboost":
        defaults = {
            "iterations": 550,
            "learning_rate": 0.06,
            "depth": 6,
            "auto_class_weights": "Balanced",
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1,
            "allow_writing_files": False,
        }
        defaults.update(cfg)
        estimator = CatBoostClassifier(**defaults)
    else:
        raise ValueError(f"Unsupported classification model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


def fit_classifier_balanced(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Fit a classification pipeline with balanced class weighting."""
    pipe = build_classifier_pipeline(model_name, params=params)
    if model_name == "xgboost":
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        pipe.fit(X_train, y_train, model__sample_weight=weights)
    else:
        pipe.fit(X_train, y_train)
    return pipe


def fit_temporal_calibrated_classifier(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    years_train: pd.Series,
    method: str = "sigmoid",
    calib_start_year: int = 2022,
    params: dict[str, Any] | None = None,
) -> CalibratedClassifierCV:
    """Fit balanced base model on earlier years and calibrate on recent 2022-2023 slice.

    Uses sklearn's FrozenEstimator so sample_weight is applied cleanly during base training
    and calibration runs without API warnings on the modern pre-holdout EV/hybrid regime.
    """
    calib_mask = (years_train >= calib_start_year).to_numpy()
    fit_mask = ~calib_mask

    base_fitted = fit_classifier_balanced(
        model_name,
        X_train.loc[fit_mask],
        y_train[fit_mask],
        params=params,
    )
    calibrated = CalibratedClassifierCV(
        estimator=FrozenEstimator(base_fitted),
        method=method,
    )
    calibrated.fit(X_train.loc[calib_mask], y_train[calib_mask])
    return calibrated


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute Macro-F1, Balanced Accuracy, Macro PR-AUC, ROC-AUC, Log Loss, and Multiclass Brier."""
    y_t = np.asarray(y_true, dtype=int)
    probs = normalize_probabilities(y_prob)
    y_pred = np.argmax(probs, axis=1)

    n_classes = len(GHG_TIER_LABELS)
    y_bin = label_binarize(y_t, classes=list(range(n_classes)))

    per_class_ap = {
        label: float(average_precision_score(y_bin[:, idx], probs[:, idx]))
        for idx, label in enumerate(GHG_TIER_LABELS)
    }
    per_class_brier = {
        label: float(brier_score_loss(y_bin[:, idx], probs[:, idx]))
        for idx, label in enumerate(GHG_TIER_LABELS)
    }
    multiclass_brier = float(np.mean(np.sum((y_bin - probs) ** 2, axis=1)))

    return {
        "macro_f1": float(f1_score(y_t, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_t, y_pred, average="weighted")),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_pred)),
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "macro_pr_auc": float(np.mean(list(per_class_ap.values()))),
        "macro_roc_auc": float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")),
        "log_loss": float(log_loss(y_t, probs, labels=list(range(n_classes)))),
        "multiclass_brier": multiclass_brier,
        "per_class_pr_auc": per_class_ap,
        "per_class_brier": per_class_brier,
        "confusion_matrix": confusion_matrix(y_t, y_pred, labels=list(range(n_classes))).tolist(),
    }


def compute_ovr_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute One-vs-Rest precision-recall curves for all 3 GHG tiers."""
    probs = normalize_probabilities(y_prob)
    y_bin = label_binarize(y_true, classes=list(range(len(GHG_TIER_LABELS))))
    curves: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(GHG_TIER_LABELS):
        precision, recall, _ = precision_recall_curve(y_bin[:, idx], probs[:, idx])
        ap = float(average_precision_score(y_bin[:, idx], probs[:, idx]))
        curves[label] = {"precision": precision, "recall": recall, "ap": ap}
    return curves


def compute_reliability_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute calibration (reliability) curves per class for Brier/calibration plotting."""
    probs = normalize_probabilities(y_prob)
    y_bin = label_binarize(y_true, classes=list(range(len(GHG_TIER_LABELS))))
    curves: dict[str, dict[str, np.ndarray]] = {}
    for idx, label in enumerate(GHG_TIER_LABELS):
        frac_pos, mean_pred = calibration_curve(
            y_bin[:, idx],
            probs[:, idx],
            n_bins=n_bins,
            strategy="quantile",
        )
        curves[label] = {"mean_pred": mean_pred, "frac_pos": frac_pos}
    return curves