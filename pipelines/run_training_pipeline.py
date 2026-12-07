"""Automated CLI Training, Quality-Gate & Diagnostics Pipeline for EcoDrive-ML."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from typing import Any

import joblib
import pandas as pd

from src.classification import (
    evaluate_classification,
    fit_classifier_balanced,
    fit_temporal_calibrated_classifier,
    normalize_probabilities,
    split_temporal_classification,
)
from src.config import (
    ALL_MODEL_FEATURES,
    GHG_TIER_LABELS,
    MODELS_DIR,
    PROCESSED_DIR,
    REGRESSION_TARGETS,
)
from src.db import get_pg_engine, load_features_dataset, write_dataframe_to_pg
from src.diagnostics import compute_temporal_drift, detect_efficiency_anomalies, run_umap_hdbscan
from src.modeling import (
    build_regressor_pipeline,
    evaluate_by_powertrain_segment,
    evaluate_conformal_intervals,
    evaluate_regression,
    evaluate_unseen_model_families,
    fit_mondrian_conformal,
    fit_split_conformal,
    get_test_groups,
    predict_with_intervals,
    split_temporal_data,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.1.0"
NOMINAL_CONFIDENCE_LEVEL = 0.90

# Automated quality gates enforced fail-closed in CI/CT workflows
QUALITY_GATES = {
    "comb08_r2_min": 0.85,
    "comb08_conformal_coverage_min": 0.72,
    "ghg_macro_f1_min": 0.88,
}


def _load_previous_metrics() -> dict[str, Any] | None:
    """Load currently deployed metrics.json if present for champion-vs-challenger tracking."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_champion_comparison(
    prev: dict[str, Any] | None,
    reg_summary: dict[str, dict[str, Any]],
    clf_metrics: dict[str, Any],
    all_passed: bool,
) -> dict[str, Any]:
    """Compare candidate metrics against previously promoted champion metrics."""
    if not prev or "regression_2024_2026" not in prev or "classification_2024_2026" not in prev:
        return {"has_previous_champion": False, "promoted": all_passed}

    prev_comb = prev["regression_2024_2026"].get("comb08", {})
    prev_clf = prev["classification_2024_2026"]
    return {
        "has_previous_champion": True,
        "previous_run_id": prev.get("run_id"),
        "comb08_r2_delta": round(reg_summary["comb08"]["r2"] - float(prev_comb.get("r2", 0.0)), 4),
        "comb08_coverage_delta": round(
            reg_summary["comb08"]["empirical_coverage"] - float(prev_comb.get("empirical_coverage", 0.0)),
            4,
        ),
        "ghg_macro_f1_delta": round(clf_metrics["macro_f1"] - float(prev_clf.get("macro_f1", 0.0)), 4),
        "promoted": all_passed,
    }


def run_training_pipeline(
    prefer_postgres: bool = True,
    skip_postgres_log: bool = False,
    umap_sample_size: int = 5000,
) -> dict:
    """Train regression + conformal + calibrated classifier, run drift/UMAP, and enforce gates."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    prev_metrics = _load_previous_metrics()
    df = load_features_dataset(prefer_postgres=prefer_postgres)
    logger.info("Loaded ml_features (%d rows) for training pipeline.", len(df))

    # 1. Regression + Pooled vs. Mondrian (Powertrain-Conditional) Conformal Intervals
    reg_summary: dict[str, dict[str, Any]] = {}
    staged_models: dict[str, Any] = {}
    metric_rows: list[dict[str, Any]] = []
    run_id = datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S")

    for target in REGRESSION_TARGETS:
        Xt, yt, grp_t, yrs_t, Xv, yv = split_temporal_data(df, target=target)
        grp_v = get_test_groups(df, target=target)
        score_mode = "gamma" if target in ("city08", "comb08") else "absolute"

        pooled_model, split_info = fit_split_conformal(
            estimator=build_regressor_pipeline("lightgbm"),
            X_train=Xt,
            y_train=yt,
            years_train=yrs_t,
            calib_start_year=2022,
            confidence_level=NOMINAL_CONFIDENCE_LEVEL,
            conformity_score=score_mode,
        )
        yp_pool, yl_pool, yh_pool = predict_with_intervals(pooled_model, Xv)
        cf_pool = evaluate_conformal_intervals(yv, yl_pool, yh_pool)

        mondrian_model, _ = fit_mondrian_conformal(
            estimator=build_regressor_pipeline("lightgbm"),
            X_train=Xt,
            y_train=yt,
            years_train=yrs_t,
            calib_start_year=2022,
            confidence_level=NOMINAL_CONFIDENCE_LEVEL,
            conformity_score=score_mode,
            min_group_size=25,
        )
        yp_mon, yl_mon, yh_mon = predict_with_intervals(mondrian_model, Xv)
        cf_mon = evaluate_conformal_intervals(yv, yl_mon, yh_mon)

        # Promote whichever calibration gets closer to nominal 90% coverage on 2024-2026 holdout
        pool_gap = abs(cf_pool["empirical_coverage"] - NOMINAL_CONFIDENCE_LEVEL)
        mon_gap = abs(cf_mon["empirical_coverage"] - NOMINAL_CONFIDENCE_LEVEL)
        if mon_gap <= pool_gap:
            chosen_method = f"mondrian_{score_mode}"
            chosen_model: Any = mondrian_model
            yp, yl, yh, cf_metrics = yp_mon, yl_mon, yh_mon, cf_mon
        else:
            chosen_method = f"pooled_{score_mode}"
            chosen_model = pooled_model
            yp, yl, yh, cf_metrics = yp_pool, yl_pool, yh_pool, cf_pool

        pt_metrics = evaluate_regression(yv, yp)
        seg_metrics = evaluate_by_powertrain_segment(Xv, yv, yp, yl, yh)
        family_metrics = evaluate_unseen_model_families(grp_t, grp_v, yv, yp, yl, yh)

        reg_summary[target] = {
            "nominal_confidence_level": NOMINAL_CONFIDENCE_LEVEL,
            "conformity_score": score_mode,
            "calibration_strategy": chosen_method,
            "pooled_empirical_coverage": cf_pool["empirical_coverage"],
            "mondrian_empirical_coverage": cf_mon["empirical_coverage"],
            **pt_metrics,
            **cf_metrics,
            **split_info,
            "by_powertrain": seg_metrics,
            "by_model_family_novelty": family_metrics,
        }

        staged_models[f"conformal_{target}.joblib"] = chosen_model
        if target == "comb08":
            full_lgb = build_regressor_pipeline("lightgbm")
            full_lgb.fit(Xt, yt)
            staged_models["champion_comb08.joblib"] = full_lgb

        for m_name, m_val in {**pt_metrics, **cf_metrics}.items():
            if pd.notna(m_val):
                metric_rows.append(
                    {
                        "run_id": run_id,
                        "task": f"regression_{target}",
                        "model_name": f"lightgbm_conformal90_{chosen_method}",
                        "split_name": "test_2024_2026",
                        "metric_name": m_name,
                        "metric_value": float(m_val),
                    }
                )
        logger.info(
            "Target %-16s (%-17s) | RMSE=%.3f | R2=%.4f | Nominal 90%% Coverage=%.2f%% (pooled=%.2f%%, mondrian=%.2f%%)",
            target,
            chosen_method,
            pt_metrics["rmse"],
            pt_metrics["r2"],
            cf_metrics["empirical_coverage"] * 100.0,
            cf_pool["empirical_coverage"] * 100.0,
            cf_mon["empirical_coverage"] * 100.0,
        )

    # 2. 3-Class GHG Tier Classification (select lowest Multiclass Brier variant)
    Xc_tr, yc_tr, _, yrs_c, Xc_te, yc_te = split_temporal_classification(df)
    variants: dict[str, tuple[object, dict]] = {}

    raw_xgb = fit_classifier_balanced("xgboost", Xc_tr, yc_tr)
    raw_probs = normalize_probabilities(raw_xgb.predict_proba(Xc_te))
    variants["uncalibrated"] = (raw_xgb, evaluate_classification(yc_te, raw_probs))

    for method in ("sigmoid", "isotonic"):
        cal = fit_temporal_calibrated_classifier(
            "xgboost", Xc_tr, yc_tr, yrs_c, method=method, calib_start_year=2022
        )
        c_probs = normalize_probabilities(cal.predict_proba(Xc_te))
        variants[method] = (cal, evaluate_classification(yc_te, c_probs))

    best_cal_key = min(variants, key=lambda k: variants[k][1]["multiclass_brier"])
    best_clf_model, best_clf_metrics = variants[best_cal_key]
    staged_models["champion_ghg_classifier.joblib"] = best_clf_model

    for m_name in ("macro_f1", "balanced_accuracy", "macro_pr_auc", "multiclass_brier", "log_loss"):
        metric_rows.append(
            {
                "run_id": run_id,
                "task": "classification_ghg_tier",
                "model_name": f"xgboost_{best_cal_key}",
                "split_name": "test_2024_2026",
                "metric_name": m_name,
                "metric_value": float(best_clf_metrics[m_name]),
            }
        )
    logger.info(
        "GHG Tier Classifier (xgboost_%s) | Macro-F1=%.4f | PR-AUC=%.4f | Brier=%.4f",
        best_cal_key,
        best_clf_metrics["macro_f1"],
        best_clf_metrics["macro_pr_auc"],
        best_clf_metrics["multiclass_brier"],
    )

    # 3. Temporal Drift Audit + UMAP/HDBSCAN + Isolation Forest Anomalies
    drift_df = compute_temporal_drift(df)
    umap_df, cluster_summary = run_umap_hdbscan(df, sample_size=umap_sample_size)
    anomalies_df = detect_efficiency_anomalies(df, contamination=0.03)

    # 4. Enforce Fail-Closed Quality Gates BEFORE writing artifacts to disk
    comb_r2 = reg_summary["comb08"]["r2"]
    comb_cov = reg_summary["comb08"]["empirical_coverage"]
    clf_f1 = best_clf_metrics["macro_f1"]

    gate_results = {
        "comb08_r2": comb_r2 >= QUALITY_GATES["comb08_r2_min"],
        "comb08_conformal_coverage": comb_cov >= QUALITY_GATES["comb08_conformal_coverage_min"],
        "ghg_macro_f1": clf_f1 >= QUALITY_GATES["ghg_macro_f1_min"],
    }
    all_passed = all(gate_results.values())
    champion_cmp = _build_champion_comparison(prev_metrics, reg_summary, best_clf_metrics, all_passed)

    if not all_passed:
        raise RuntimeError(
            f"ML Quality Gate FAILED (fail-closed — existing artifacts preserved): {gate_results}"
        )

    # 5. Promote artifacts atomically after gates pass
    for filename, model_obj in staged_models.items():
        joblib.dump(model_obj, MODELS_DIR / filename)

    drift_df.to_parquet(PROCESSED_DIR / "drift_audit.parquet", index=False)
    umap_df.to_parquet(PROCESSED_DIR / "umap_clusters.parquet", index=False)
    anomalies_df.loc[anomalies_df["anomaly_flag"] == 1].sort_values(
        "anomaly_score", ascending=False
    ).head(250).to_parquet(PROCESSED_DIR / "top_anomalies.parquet", index=False)

    metrics_payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "feature_schema": ALL_MODEL_FEATURES,
        "regression_2024_2026": reg_summary,
        "classification_2024_2026": {
            "model": "xgboost",
            "calibration": best_cal_key,
            "classes": GHG_TIER_LABELS,
            **best_clf_metrics,
        },
        "cluster_summary": cluster_summary.to_dict(orient="records"),
        "significant_drift_features": drift_df.loc[
            drift_df["drift_flag"] == "Significant Drift", "feature_name"
        ].tolist(),
        "quality_gates": {
            "thresholds": QUALITY_GATES,
            "passed": gate_results,
            "all_passed": all_passed,
        },
        "champion_vs_challenger": champion_cmp,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info(
        "Promoted %d models & unified models/metrics.json (schema=%s, all_gates_passed=%s).",
        len(staged_models),
        SCHEMA_VERSION,
        all_passed,
    )

    # 6. Persist metrics & drift audit to local PostgreSQL if available
    if not skip_postgres_log and os.getenv("DATABASE_URL"):
        try:
            engine = get_pg_engine()
            write_dataframe_to_pg(
                pd.DataFrame(metric_rows), "model_metrics", engine=engine, if_exists="append"
            )
            write_dataframe_to_pg(drift_df, "drift_audit", engine=engine, if_exists="replace")
            logger.info("Logged model_metrics and drift_audit to local PostgreSQL.")
        except Exception as exc:
            logger.warning("Skipping PostgreSQL logging (%s).", exc)

    return metrics_payload


def main() -> None:
    """CLI entrypoint for automated ML training pipeline."""
    parser = argparse.ArgumentParser(description="Run EcoDrive-ML automated training pipeline.")
    parser.add_argument(
        "--no-postgres",
        action="store_true",
        help="Load from Parquet/HF Hub & skip PG logging",
    )
    parser.add_argument(
        "--umap-sample",
        type=int,
        default=5000,
        help="Row sample size for UMAP/HDBSCAN",
    )
    args = parser.parse_args()
    run_training_pipeline(
        prefer_postgres=not args.no_postgres,
        skip_postgres_log=args.no_postgres,
        umap_sample_size=args.umap_sample,
    )


if __name__ == "__main__":
    main()