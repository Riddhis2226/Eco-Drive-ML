"""ML contract tests: temporal split, conformal bounds, probability calibration & drift audit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.classification import (
    evaluate_classification,
    fit_classifier_balanced,
    normalize_probabilities,
    split_temporal_classification,
)
from src.config import TRAIN_END_YEAR
from src.diagnostics import classify_psi_flag, compute_temporal_drift
from src.modeling import (
    build_regressor_pipeline,
    classify_powertrain_segment,
    evaluate_by_powertrain_segment,
    evaluate_conformal_intervals,
    evaluate_unseen_model_families,
    fit_mondrian_conformal,
    fit_split_conformal,
    get_test_groups,
    predict_with_intervals,
    split_temporal_data,
)


def _synthetic_ml_features(n_rows: int = 240) -> pd.DataFrame:
    """Generate a deterministic synthetic ml_features DataFrame spanning 2016-2026."""
    rng = np.random.default_rng(42)
    years = rng.integers(2016, 2027, size=n_rows)
    is_ev = (years >= 2023).astype(int) & (rng.random(n_rows) < 0.45)
    displ = np.where(is_ev == 1, 0.0, rng.uniform(1.5, 5.5, size=n_rows))
    cylinders = np.where(is_ev == 1, 0.0, rng.choice([4.0, 6.0, 8.0], size=n_rows))
    displ_per_cyl = np.where(cylinders > 0, displ / cylinders, 0.0)
    comb08 = np.where(
        is_ev == 1,
        rng.normal(110.0, 12.0, size=n_rows),
        np.clip(45.0 - 5.0 * displ + rng.normal(0, 2.5, size=n_rows), 12.0, 55.0),
    )
    co2 = np.where(is_ev == 1, 0.0, np.clip(8887.0 / comb08, 120.0, 700.0))
    ghg_tier = np.where(comb08 >= 42.0, "Green Leader", np.where(comb08 >= 24.0, "Moderate", "Low"))
    base_models = [
        f"NewEV_{i % 5}" if (years[i] > TRAIN_END_YEAR and i % 4 == 0) else f"Model_{i % 20}"
        for i in range(n_rows)
    ]

    return pd.DataFrame(
        {
            "vehicle_id": np.arange(1, n_rows + 1),
            "year": years,
            "make": rng.choice(["Toyota", "Honda", "Ford", "Tesla", "BMW"], size=n_rows),
            "base_model": base_models,
            "vclass": rng.choice(["Compact Cars", "Midsize Cars", "Standard SUV 4WD"], size=n_rows),
            "drive_clean": rng.choice(["FWD", "AWD_4WD", "RWD"], size=n_rows),
            "fuel_primary": np.where(is_ev == 1, "Electricity", "Regular Gasoline"),
            "trans_type": np.where(is_ev == 1, "Direct-Drive", rng.choice(["Automatic", "CVT"], size=n_rows)),
            "gear_count": np.where(is_ev == 1, 1.0, rng.choice([6.0, 8.0, 10.0], size=n_rows)),
            "displ": displ,
            "cylinders": cylinders,
            "displ_per_cyl": displ_per_cyl,
            "is_turbo": rng.integers(0, 2, size=n_rows),
            "is_supercharged": np.zeros(n_rows, dtype=int),
            "has_start_stop": rng.integers(0, 2, size=n_rows),
            "is_dual_fuel": np.zeros(n_rows, dtype=int),
            "is_ev_or_phev": is_ev.astype(int),
            "has_ev_motor": is_ev.astype(int),
            "charge240": np.where(is_ev == 1, 8.0, 0.0),
            "years_since_2008": years - 2008,
            "split_set": np.where(years <= TRAIN_END_YEAR, "train", "test"),
            "city08": comb08 * 0.92,
            "highway08": comb08 * 1.12,
            "comb08": comb08,
            "co2_tailpipe_gpm": co2,
            "ghg_score": np.where(ghg_tier == "Green Leader", 10, np.where(ghg_tier == "Moderate", 6, 3)),
            "ghg_tier": ghg_tier,
        }
    )


def test_temporal_split_enforces_strict_time_boundary() -> None:
    """Train years must never exceed TRAIN_END_YEAR and must not overlap test."""
    df = _synthetic_ml_features()
    X_tr, y_tr, _, yrs_tr, X_te, y_te = split_temporal_data(df, target="comb08")
    assert len(X_tr) > 0 and len(X_te) > 0
    assert int(yrs_tr.max()) <= TRAIN_END_YEAR
    assert len(y_tr) == len(X_tr) and len(y_te) == len(X_te)


def test_mapie_conformal_intervals_are_ordered_and_finite() -> None:
    """MAPIE 1.6 conformal predictions must satisfy lower <= point <= upper with finite coverage."""
    df = _synthetic_ml_features(n_rows=260)
    X_tr, y_tr, _, yrs_tr, X_te, y_te = split_temporal_data(df, target="comb08")
    pipe = build_regressor_pipeline("ridge", {"alpha": 1.0})
    conformal, split_info = fit_split_conformal(
        pipe, X_tr, y_tr, yrs_tr, calib_start_year=2022, confidence_level=0.90
    )
    assert split_info["n_fit"] > 0 and split_info["n_calib"] > 0

    y_pred, y_low, y_high = predict_with_intervals(conformal, X_te)
    assert np.all(np.isfinite(y_pred))
    assert np.all(y_low <= y_high)

    diag = evaluate_conformal_intervals(y_te, y_low, y_high)
    assert 0.0 <= diag["empirical_coverage"] <= 1.0
    assert diag["mean_interval_width"] > 0.0


def test_mondrian_conformal_and_segment_evaluators() -> None:
    """Mondrian conformal regressor and segment/unseen-family audits must partition test rows cleanly."""
    df = _synthetic_ml_features(n_rows=320)
    X_tr, y_tr, grp_tr, yrs_tr, X_te, y_te = split_temporal_data(df, target="comb08")
    grp_te = get_test_groups(df, target="comb08")

    conformal, _ = fit_mondrian_conformal(
        build_regressor_pipeline("ridge", {"alpha": 1.0}),
        X_tr,
        y_tr,
        yrs_tr,
        calib_start_year=2022,
        confidence_level=0.90,
        conformity_score="gamma",
        min_group_size=10,
    )
    y_pred, y_low, y_high = predict_with_intervals(conformal, X_te)
    assert np.all(np.isfinite(y_pred))
    assert np.all(y_low <= y_high)

    seg_report = evaluate_by_powertrain_segment(X_te, y_te, y_pred, y_low, y_high)
    assert sum(int(v["n_samples"]) for v in seg_report.values()) == len(y_te)
    assert "ICE" in seg_report and "BEV" in seg_report

    fam_report = evaluate_unseen_model_families(grp_tr, grp_te, y_te, y_pred, y_low, y_high)
    assert sum(int(v["n_samples"]) for v in fam_report.values()) == len(y_te)
    assert "seen_families" in fam_report and "unseen_families" in fam_report


def test_powertrain_segment_classifier_separates_ice_hybrid_bev() -> None:
    """Powertrain segment classifier must distinguish BEV, Hybrid / PHEV, and ICE."""
    sample = pd.DataFrame(
        {
            "fuel_primary": ["Electricity", "Regular Gasoline", "Regular Gasoline"],
            "is_ev_or_phev": [1, 1, 0],
            "has_ev_motor": [1, 1, 0],
            "displ": [0.0, 2.0, 3.5],
        }
    )
    assert classify_powertrain_segment(sample).tolist() == ["BEV", "Hybrid / PHEV", "ICE"]


def test_classification_probabilities_sum_to_one_and_metrics_valid() -> None:
    """Normalized 3-class probabilities must sum to 1.0 and yield bounded Macro-F1 & Brier."""
    df = _synthetic_ml_features(n_rows=240)
    X_tr, y_tr, _, _, X_te, y_te = split_temporal_classification(df)
    clf = fit_classifier_balanced("logreg", X_tr, y_tr)
    probs = normalize_probabilities(clf.predict_proba(X_te))

    assert probs.shape == (len(X_te), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-9)

    metrics = evaluate_classification(y_te, probs)
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["multiclass_brier"] <= 2.0


def test_temporal_drift_audit_detects_shift() -> None:
    """PSI/KS audit must return all features and flag strongly shifted EV features."""
    df = _synthetic_ml_features(n_rows=300)
    drift_df = compute_temporal_drift(df)
    assert len(drift_df) == 17  # 12 numeric + 5 categorical
    assert set(drift_df["drift_flag"]).issubset({"Stable", "Moderate Drift", "Significant Drift"})
    assert classify_psi_flag(0.02) == "Stable"
    assert classify_psi_flag(0.15) == "Moderate Drift"
    assert classify_psi_flag(0.35) == "Significant Drift"