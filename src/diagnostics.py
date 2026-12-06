"""Unsupervised manifolds (UMAP + HDBSCAN), Isolation Forest anomalies, TreeSHAP & PSI/KS drift."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import umap
from scipy.stats import ks_2samp
from sklearn.cluster import HDBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)


def _compute_numeric_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature using quantile bins."""
    exp_clean = expected[~np.isnan(expected)]
    act_clean = actual[~np.isnan(actual)]
    if len(exp_clean) < 10 or len(act_clean) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 3:
        vals = np.union1d(np.unique(exp_clean), np.unique(act_clean))
        exp_counts = np.array([np.sum(exp_clean == v) for v in vals], dtype=float)
        act_counts = np.array([np.sum(act_clean == v) for v in vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(exp_clean, bins=edges)
        act_counts, _ = np.histogram(act_clean, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1.0), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1.0), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _compute_categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    """Compute Population Stability Index (PSI) for a categorical feature."""
    exp_dist = expected.fillna("Missing").astype(str).value_counts(normalize=True)
    act_dist = actual.fillna("Missing").astype(str).value_counts(normalize=True)
    categories = exp_dist.index.union(act_dist.index)

    eps = 1e-6
    exp_pct = np.clip(exp_dist.reindex(categories, fill_value=0.0).to_numpy(dtype=float), eps, 1.0)
    act_pct = np.clip(act_dist.reindex(categories, fill_value=0.0).to_numpy(dtype=float), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi_flag(psi: float) -> str:
    """Classify PSI magnitude into standard drift monitoring tiers."""
    if psi < 0.10:
        return "Stable"
    if psi < 0.25:
        return "Moderate Drift"
    return "Significant Drift"


def compute_temporal_drift(
    df: pd.DataFrame,
    train_label: str = "2008-2023",
    test_label: str = "2024-2026",
) -> pd.DataFrame:
    """Audit covariate shift between train (<=2023) and test (>=2024) using PSI & KS-test."""
    train_df = df.loc[df["split_set"] == "train"]
    test_df = df.loc[df["split_set"] == "test"]

    rows: list[dict[str, Any]] = []
    for col in NUMERIC_FEATURES:
        tr_vals = train_df[col].to_numpy(dtype=float)
        te_vals = test_df[col].to_numpy(dtype=float)
        psi = _compute_numeric_psi(tr_vals, te_vals)
        tr_clean = tr_vals[~np.isnan(tr_vals)]
        te_clean = te_vals[~np.isnan(te_vals)]
        if len(tr_clean) > 0 and len(te_clean) > 0:
            ks_res = ks_2samp(tr_clean, te_clean)
            ks_stat, ks_pval = float(ks_res.statistic), float(ks_res.pvalue)
        else:
            ks_stat, ks_pval = float("nan"), float("nan")
        rows.append(
            {
                "feature_name": col,
                "feature_type": "numeric",
                "train_window": train_label,
                "test_window": test_label,
                "psi": round(psi, 4),
                "ks_statistic": round(ks_stat, 4),
                "ks_pvalue": ks_pval,
                "drift_flag": classify_psi_flag(psi),
            }
        )

    for col in CATEGORICAL_FEATURES:
        psi = _compute_categorical_psi(train_df[col], test_df[col])
        rows.append(
            {
                "feature_name": col,
                "feature_type": "categorical",
                "train_window": train_label,
                "test_window": test_label,
                "psi": round(psi, 4),
                "ks_statistic": np.nan,
                "ks_pvalue": np.nan,
                "drift_flag": classify_psi_flag(psi),
            }
        )

    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def run_umap_hdbscan(
    df: pd.DataFrame,
    sample_size: int = 5000,
    min_cluster_size: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Embed vehicle engineering specs with UMAP 0.6 and cluster with native sklearn HDBSCAN."""
    sample = (
        df.sample(n=min(sample_size, len(df)), random_state=RANDOM_STATE)
        .reset_index(drop=True)
        .copy()
    )

    embed_cols = [
        "displ",
        "cylinders",
        "displ_per_cyl",
        "gear_count",
        "is_turbo",
        "is_supercharged",
        "has_start_stop",
        "is_dual_fuel",
        "is_ev_or_phev",
        "charge240",
        "comb08",
        "co2_tailpipe_gpm",
    ]
    mat = SimpleImputer(strategy="median").fit_transform(sample[embed_cols])
    mat_scaled = StandardScaler().fit_transform(mat)

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.15,
        n_components=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
        compatibility_layout=False,
    )
    coords = reducer.fit_transform(mat_scaled)
    sample["umap_1"] = coords[:, 0]
    sample["umap_2"] = coords[:, 1]

    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=15, copy=True)
    sample["cluster_id"] = clusterer.fit_predict(coords)

    summary = (
        sample.groupby("cluster_id")
        .agg(
            n_vehicles=("vehicle_id", "count"),
            median_comb_mpg=("comb08", "median"),
            median_co2_gpm=("co2_tailpipe_gpm", "median"),
            median_displ=("displ", "median"),
            ev_share_pct=("is_ev_or_phev", lambda s: round(float(s.mean()) * 100.0, 1)),
            turbo_share_pct=("is_turbo", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
        .reset_index()
        .sort_values("median_comb_mpg", ascending=False)
        .reset_index(drop=True)
    )
    return sample, summary


def detect_efficiency_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Flag engineering outliers using IsolationForest on specs + efficiency metrics."""
    work = df.copy()
    iso_cols = [
        "displ",
        "cylinders",
        "displ_per_cyl",
        "gear_count",
        "is_turbo",
        "is_ev_or_phev",
        "comb08",
        "co2_tailpipe_gpm",
    ]
    mat = SimpleImputer(strategy="median").fit_transform(work[iso_cols])
    mat_scaled = StandardScaler().fit_transform(mat)

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    work["anomaly_flag"] = (iso.fit_predict(mat_scaled) == -1).astype(int)
    work["anomaly_score"] = -iso.decision_function(mat_scaled)
    return work


def _aggregate_shap_to_original_features(
    shap_values: np.ndarray,
    transformed_names: list[str],
) -> pd.DataFrame:
    """Map preprocessed ColumnTransformer feature names back to original domain features."""
    orig_map: dict[str, list[int]] = {feat: [] for feat in ALL_MODEL_FEATURES}
    for idx, raw_name in enumerate(transformed_names):
        clean_name = raw_name.split("__", 1)[-1]
        if clean_name in orig_map:
            orig_map[clean_name].append(idx)
            continue
        matched = False
        for cat_col in CATEGORICAL_FEATURES:
            if clean_name.startswith(f"{cat_col}_"):
                orig_map[cat_col].append(idx)
                matched = True
                break
        if not matched:
            orig_map.setdefault(clean_name, []).append(idx)

    aggregated: dict[str, np.ndarray] = {}
    for feat, indices in orig_map.items():
        if indices:
            aggregated[feat] = shap_values[:, indices].sum(axis=1)
    return pd.DataFrame(aggregated)


def compute_tree_shap_importance(
    tree_pipeline: Pipeline,
    X_sample: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Compute aggregated TreeSHAP values for a fitted sklearn preprocessing + tree Pipeline."""
    preprocessor = tree_pipeline.named_steps["preprocessor"]
    model = tree_pipeline.named_steps["model"]

    X_trans = preprocessor.transform(X_sample)
    feat_names = list(preprocessor.get_feature_names_out())

    explainer = shap.TreeExplainer(model)
    raw_shap = np.asarray(explainer.shap_values(X_trans), dtype=float)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    agg_df = _aggregate_shap_to_original_features(raw_shap, feat_names)
    global_df = (
        pd.DataFrame(
            {
                "feature": agg_df.columns,
                "mean_abs_shap": agg_df.abs().mean(axis=0).to_numpy(),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return global_df, agg_df, base_val


def explain_single_vehicle(
    tree_pipeline: Pipeline,
    vehicle_row: pd.DataFrame,
) -> tuple[float, pd.DataFrame]:
    """Return base prediction value and sorted per-feature SHAP contributions for 1 vehicle."""
    _, agg_df, base_val = compute_tree_shap_importance(tree_pipeline, vehicle_row.iloc[[0]])
    contrib = (
        pd.DataFrame(
            {
                "feature": agg_df.columns,
                "shap_value": agg_df.iloc[0].to_numpy(dtype=float),
                "feature_value": [vehicle_row.iloc[0][c] for c in agg_df.columns],
            }
        )
        .assign(abs_val=lambda d: d["shap_value"].abs())
        .sort_values("abs_val", ascending=False)
        .drop(columns=["abs_val"])
        .reset_index(drop=True)
    )
    return base_val, contrib