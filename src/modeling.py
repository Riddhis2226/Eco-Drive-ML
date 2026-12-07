"""Leakage-free regression modeling, Optuna HPO, Stacking, and Conformal Uncertainty."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from mapie.regression import SplitConformalRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)
from src.features import assert_zero_leakage

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def classify_powertrain_segment(df: pd.DataFrame) -> pd.Series:
    """Classify vehicles into BEV, Hybrid / PHEV, or ICE strictly from physical input specs."""
    fuel = df["fuel_primary"].astype(str)
    is_ev_phev = pd.to_numeric(df["is_ev_or_phev"], errors="coerce").fillna(0).astype(int)
    has_motor = pd.to_numeric(df["has_ev_motor"], errors="coerce").fillna(0).astype(int)
    displ = pd.to_numeric(df["displ"], errors="coerce").fillna(0.0)

    is_bev = (fuel == "Electricity") | ((is_ev_phev == 1) & (displ <= 0.01))
    is_hybrid = (~is_bev) & ((is_ev_phev == 1) | (has_motor == 1))

    segments = np.where(is_bev, "BEV", np.where(is_hybrid, "Hybrid / PHEV", "ICE"))
    return pd.Series(segments, index=df.index, name="powertrain_segment")


def split_temporal_data(
    df: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """Split ml_features strictly by temporal split_set (2008-2023 train vs 2024-2026 test).

    Returns:
        (X_train, y_train, groups_train, years_train, X_test, y_test)
    """
    assert_zero_leakage(ALL_MODEL_FEATURES)
    valid = df.dropna(subset=[target]).copy()

    train_df = valid.loc[valid["split_set"] == "train"].reset_index(drop=True)
    test_df = valid.loc[valid["split_set"] == "test"].reset_index(drop=True)

    return (
        train_df[ALL_MODEL_FEATURES],
        train_df[target].astype(float),
        train_df["base_model"].astype(str),
        train_df["year"].astype(int),
        test_df[ALL_MODEL_FEATURES],
        test_df[target].astype(float),
    )


def get_test_groups(df: pd.DataFrame, target: str) -> pd.Series:
    """Return base_model group labels aligned with the temporal test split for a target."""
    valid = df.dropna(subset=[target])
    test_df = valid.loc[valid["split_set"] == "test"].reset_index(drop=True)
    return test_df["base_model"].astype(str)


def build_preprocessor() -> ColumnTransformer:
    """Build a leakage-free sklearn ColumnTransformer for numeric & categorical specs."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def evaluate_regression(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and safe MAPE (excluding exact-zero targets like EV CO2)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    nonzero_mask = np.abs(y_t) > 1e-6
    mape = (
        float(np.mean(np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask])) * 100.0)
        if np.any(nonzero_mask)
        else float("nan")
    )
    r2_val = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.std(y_t) > 1e-9 else float("nan")
    return {
        "rmse": float(root_mean_squared_error(y_t, y_p)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "r2": r2_val,
        "mape": mape,
    }


def build_regressor_pipeline(
    model_name: str,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a full preprocessing + regression Pipeline for the requested estimator."""
    cfg = dict(params or {})

    if model_name == "ridge":
        estimator: Any = Ridge(alpha=cfg.pop("alpha", 1.0))
    elif model_name == "lightgbm":
        defaults: dict[str, Any] = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "subsample_for_bin": 50000,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        defaults.update(cfg)
        estimator = LGBMRegressor(**defaults)
    elif model_name == "xgboost":
        defaults = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 7,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "tree_method": "hist",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        defaults.update(cfg)
        estimator = XGBRegressor(**defaults)
    elif model_name == "catboost":
        defaults = {
            "iterations": 600,
            "learning_rate": 0.06,
            "depth": 7,
            "random_seed": RANDOM_STATE,
            "verbose": 0,
            "thread_count": -1,
            "allow_writing_files": False,
        }
        defaults.update(cfg)
        estimator = CatBoostRegressor(**defaults)
    else:
        raise ValueError(f"Unsupported regression model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


def tune_regressor_optuna(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series,
    n_trials: int = 15,
    n_splits: int = 5,
) -> tuple[dict[str, Any], float, list[float]]:
    """Run Optuna TPE hyperparameter optimization with GroupKFold CV grouped by base_model."""
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X_train, y_train, groups=groups))
    trial_history: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        if model_name == "lightgbm":
            params: dict[str, Any] = {
                "n_estimators": trial.suggest_int("n_estimators", 250, 800),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            }
        elif model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 250, 800),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        elif model_name == "catboost":
            params = {
                "iterations": trial.suggest_int("iterations", 350, 900),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                "depth": trial.suggest_int("depth", 5, 9),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
            }
        else:
            raise ValueError(f"Optuna tuning not configured for {model_name}")

        fold_rmses: list[float] = []
        for tr_idx, va_idx in splits:
            pipe = build_regressor_pipeline(model_name, params=params)
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds = pipe.predict(X_train.iloc[va_idx])
            fold_rmses.append(float(root_mean_squared_error(y_train.iloc[va_idx], preds)))

        mean_rmse = float(np.mean(fold_rmses))
        trial_history.append(mean_rmse)
        return mean_rmse

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value), trial_history


def build_stacking_pipeline(
    best_params_by_model: dict[str, dict[str, Any]],
) -> Pipeline:
    """Build a StackingRegressor combining tuned LightGBM, XGBoost 3, and CatBoost."""
    lgb_cfg = {
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
        **best_params_by_model.get("lightgbm", {}),
    }
    xgb_cfg = {
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        **best_params_by_model.get("xgboost", {}),
    }
    cat_cfg = {
        "random_seed": RANDOM_STATE,
        "verbose": 0,
        "thread_count": -1,
        "allow_writing_files": False,
        **best_params_by_model.get("catboost", {}),
    }

    stack = StackingRegressor(
        estimators=[
            ("lightgbm", LGBMRegressor(**lgb_cfg)),
            ("xgboost", XGBRegressor(**xgb_cfg)),
            ("catboost", CatBoostRegressor(**cat_cfg)),
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 20)),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", stack),
        ]
    )


class MondrianConformalRegressor:
    """Powertrain-conditional (Mondrian) split conformal regressor.

    Computes separate finite-sample conformal quantiles per powertrain segment
    (BEV, Hybrid / PHEV, ICE) so uncertainty bands adapt to distinct residual
    scales under temporal EV distribution shift.
    """

    def __init__(
        self,
        estimator: Pipeline,
        confidence_level: float = 0.90,
        conformity_score: str = "gamma",
        min_group_size: int = 25,
    ) -> None:
        self.estimator = estimator
        self.confidence_level = float(confidence_level)
        self.conformity_score = conformity_score
        self.min_group_size = int(min_group_size)
        self.group_quantiles_: dict[str, float] = {}
        self.global_quantile_: float = 0.0

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, confidence_level: float) -> float:
        n = len(scores)
        q_level = min(1.0, float(np.ceil((n + 1) * confidence_level) / n))
        return float(np.quantile(scores, q_level, method="higher"))

    def _compute_scores(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        residuals = np.abs(y_true - y_pred)
        if self.conformity_score == "gamma":
            return residuals / np.maximum(np.abs(y_pred), 1.0)
        return residuals

    def conformalize(self, X_calib: pd.DataFrame, y_calib: pd.Series) -> MondrianConformalRegressor:
        """Calibrate per-powertrain conformal quantiles on a held-out calibration window."""
        y_true = np.asarray(y_calib, dtype=float)
        y_pred = np.asarray(self.estimator.predict(X_calib), dtype=float)
        scores = self._compute_scores(y_true, y_pred)
        self.global_quantile_ = self._finite_sample_quantile(scores, self.confidence_level)

        segments = classify_powertrain_segment(X_calib).to_numpy()
        self.group_quantiles_ = {}
        for seg in ("ICE", "Hybrid / PHEV", "BEV"):
            mask = segments == seg
            if int(np.sum(mask)) >= self.min_group_size:
                self.group_quantiles_[seg] = self._finite_sample_quantile(
                    scores[mask], self.confidence_level
                )
            else:
                self.group_quantiles_[seg] = self.global_quantile_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return point predictions from the underlying fitted estimator."""
        return np.asarray(self.estimator.predict(X), dtype=float)

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return point predictions and (n, 2) conformal [lower, upper] bounds."""
        y_pred = self.predict(X)
        segments = classify_powertrain_segment(X).to_numpy()
        q_vals = np.array(
            [self.group_quantiles_.get(seg, self.global_quantile_) for seg in segments],
            dtype=float,
        )
        if self.conformity_score == "gamma":
            half_width = q_vals * np.maximum(np.abs(y_pred), 1.0)
        else:
            half_width = q_vals
        lower = y_pred - half_width
        upper = y_pred + half_width
        return y_pred, np.column_stack([lower, upper])


def fit_split_conformal(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    years_train: pd.Series,
    calib_start_year: int = 2022,
    confidence_level: float = 0.90,
    conformity_score: str = "absolute",
) -> tuple[SplitConformalRegressor, dict[str, int]]:
    """Fit base estimator on earlier years and conformalize on recent pre-test years via MAPIE 1.6.

    Use conformity_score="gamma" for strictly positive heteroscedastic MPG/MPGe targets so
    interval widths scale proportionally across ICE (15-45 MPG) and EV (60-150 MPGe) regimes.
    """
    calib_mask = years_train >= calib_start_year
    fit_mask = ~calib_mask

    X_fit, y_fit = X_train.loc[fit_mask], y_train.loc[fit_mask]
    X_calib, y_calib = X_train.loc[calib_mask], y_train.loc[calib_mask]

    estimator.fit(X_fit, y_fit)
    conformal = SplitConformalRegressor(
        estimator=estimator,
        confidence_level=confidence_level,
        conformity_score=conformity_score,
        prefit=True,
    )
    conformal.conformalize(X_calib, y_calib)
    split_info = {"n_fit": int(len(X_fit)), "n_calib": int(len(X_calib))}
    return conformal, split_info


def fit_mondrian_conformal(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    years_train: pd.Series,
    calib_start_year: int = 2022,
    confidence_level: float = 0.90,
    conformity_score: str = "gamma",
    min_group_size: int = 25,
) -> tuple[MondrianConformalRegressor, dict[str, int]]:
    """Fit base estimator on earlier years and calibrate powertrain-conditional quantiles."""
    calib_mask = years_train >= calib_start_year
    fit_mask = ~calib_mask

    X_fit, y_fit = X_train.loc[fit_mask], y_train.loc[fit_mask]
    X_calib, y_calib = X_train.loc[calib_mask], y_train.loc[calib_mask]

    estimator.fit(X_fit, y_fit)
    conformal = MondrianConformalRegressor(
        estimator=estimator,
        confidence_level=confidence_level,
        conformity_score=conformity_score,
        min_group_size=min_group_size,
    ).conformalize(X_calib, y_calib)
    split_info = {"n_fit": int(len(X_fit)), "n_calib": int(len(X_calib))}
    return conformal, split_info


def predict_with_intervals(
    conformal_model: SplitConformalRegressor | MondrianConformalRegressor,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 1D point predictions plus lower and upper conformal bounds."""
    y_pred, y_pis = conformal_model.predict_interval(X)
    y_pred_1d = np.asarray(y_pred, dtype=float).reshape(-1)
    pis = np.asarray(y_pis, dtype=float)
    if pis.ndim == 3:
        lower = pis[:, 0, 0]
        upper = pis[:, 1, 0]
    else:
        lower = pis[:, 0]
        upper = pis[:, 1]
    return y_pred_1d, lower, upper


def evaluate_conformal_intervals(
    y_true: pd.Series | np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> dict[str, float]:
    """Compute empirical coverage and interval width diagnostics."""
    y_t = np.asarray(y_true, dtype=float)
    covered = (y_t >= y_lower) & (y_t <= y_upper)
    widths = y_upper - y_lower
    return {
        "empirical_coverage": float(np.mean(covered)),
        "mean_interval_width": float(np.mean(widths)),
        "median_interval_width": float(np.median(widths)),
    }


def evaluate_by_powertrain_segment(
    X_test: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute point accuracy, empirical coverage, and interval width per powertrain segment."""
    segments = classify_powertrain_segment(X_test).to_numpy()
    y_t = np.asarray(y_true, dtype=float)
    results: dict[str, dict[str, float | int]] = {}

    for seg in ("ICE", "Hybrid / PHEV", "BEV"):
        mask = segments == seg
        n_seg = int(np.sum(mask))
        if n_seg == 0:
            continue
        pt = evaluate_regression(y_t[mask], y_pred[mask])
        cf = evaluate_conformal_intervals(y_t[mask], y_lower[mask], y_upper[mask])
        results[seg] = {
            "n_samples": n_seg,
            "rmse": pt["rmse"],
            "mae": pt["mae"],
            "r2": pt["r2"] if np.isfinite(pt["r2"]) else None,
            **cf,
        }
    return results


def evaluate_unseen_model_families(
    groups_train: pd.Series,
    groups_test: pd.Series,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Evaluate holdout performance separately on seen vs. completely unseen base_model families."""
    seen_set = set(groups_train.astype(str).unique())
    is_seen = groups_test.astype(str).isin(seen_set).to_numpy()
    y_t = np.asarray(y_true, dtype=float)

    results: dict[str, dict[str, float | int]] = {}
    for label, mask in (("seen_families", is_seen), ("unseen_families", ~is_seen)):
        n_rows = int(np.sum(mask))
        if n_rows == 0:
            continue
        pt = evaluate_regression(y_t[mask], y_pred[mask])
        cf = evaluate_conformal_intervals(y_t[mask], y_lower[mask], y_upper[mask])
        results[label] = {
            "n_samples": n_rows,
            "rmse": pt["rmse"],
            "mae": pt["mae"],
            "r2": pt["r2"] if np.isfinite(pt["r2"]) else None,
            **cf,
        }
    return results