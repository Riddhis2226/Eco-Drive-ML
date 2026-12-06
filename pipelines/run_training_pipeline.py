"""Automated CLI Training, Quality-Gate & Diagnostics Pipeline for EcoDrive-ML."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime

import joblib
import pandas as pd

from src.classification import (
    evaluate_classification,
    fit_classifier_balanced,
    fit_temporal_calibrated_classifier,
    normalize_probabilities,
    split_temporal_classification,
)
from src.config import GHG_TIER_LABELS, MODELS_DIR, PROCESSED_DIR, REGRESSION_TARGETS
from src.db import get_pg_engine, load_features_dataset, write_dataframe_to_pg
from src.diagnostics import compute_temporal_drift, detect_efficiency_anomalies, run_umap_hdbscan
from src.modeling import (
    build_regressor_pipeline,
    evaluate_conformal_intervals,
    evaluate_regression,
    fit_split_conformal,
    predict_with_intervals,
    split_temporal_data,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Automated quality gates enforced in CI/CT workflows
QUALITY_GATES = {
    "comb08_r2_min": 0.85,
    "comb08_conformal_coverage_min": 0.72,  # Drift-aware floor under 3-year temporal EV shift
    "ghg_macro_f1_min": 0.88,
}


def run_training_pipeline(
    prefer_postgres: bool = True,
    skip_postgres_log: bool = False,
    umap_sample_size: int = 5000,
) -> dict:
    """Train regression + conformal + calibrated classifier, run drift/UMAP, and enforce gates."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_features_dataset(prefer_postgres=prefer_postgres)
    logger.info("Loaded ml_features (%d rows) for training pipeline.", len(df))

    # 1. Regression + MAPIE 1.6 90% Conformal Intervals across all 3 targets
    reg_summary: dict[str, dict] = {}
    metric_rows: list[dict] = []
    run_id = datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S")

    for target in REGRESSION_TARGETS:
        Xt, yt, _, yrs_t, Xv, yv = split_temporal_data(df, target=target)
        base_pipe = build_regressor_pipeline("lightgbm")
        # Use heteroscedastic gamma conformity score for strictly positive MPG/MPGe targets
        score_mode = "gamma" if target in ("city08", "comb08") else "absolute"
        conf_model, split_info = fit_split_conformal(
            estimator=base_pipe,
            X_train=Xt,
            y_train=yt,
            years_train=yrs_t,
            calib_start_year=2022,
            confidence_level=0.90,
            conformity_score=score_mode,
        )
        yp, yl, yh = predict_with_intervals(conf_model, Xv)
        pt_metrics = evaluate_regression(yv, yp)
        cf_metrics = evaluate_conformal_intervals(yv, yl, yh)
        reg_summary[target] = {
            "conformity_score": score_mode,
            **pt_metrics,
            **cf_metrics,
            **split_info,
        }

        joblib.dump(conf_model, MODELS_DIR / f"conformal_{target}.joblib")
        if target == "comb08":
            full_lgb = build_regressor_pipeline("lightgbm")
            full_lgb.fit(Xt, yt)
            joblib.dump(full_lgb, MODELS_DIR / "champion_comb08.joblib")

        for m_name, m_val in {**pt_metrics, **cf_metrics}.items():
            if pd.notna(m_val):
                metric_rows.append(
                    {
                        "run_id": run_id,
                        "task": f"regression_{target}",
                        "model_name": f"lightgbm_conformal90_{score_mode}",
                        "split_name": "test_2024_2026",
                        "metric_name": m_name,
                        "metric_value": float(m_val),
                    }
                )
        logger.info(
            "Target %-16s (%-8s) | RMSE=%.3f | R2=%.4f | 90%% Coverage=%.2f%%",
            target,
            score_mode,
            pt_metrics["rmse"],
            pt_metrics["r2"],
            cf_metrics["empirical_coverage"] * 100.0,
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
    joblib.dump(best_clf_model, MODELS_DIR / "champion_ghg_classifier.joblib")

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

    drift_df.to_parquet(PROCESSED_DIR / "drift_audit.parquet", index=False)
    umap_df.to_parquet(PROCESSED_DIR / "umap_clusters.parquet", index=False)
    anomalies_df.loc[anomalies_df["anomaly_flag"] == 1].sort_values(
        "anomaly_score", ascending=False
    ).head(250).to_parquet(PROCESSED_DIR / "top_anomalies.parquet", index=False)

    # 4. Enforce Automated Quality Gates
    comb_r2 = reg_summary["comb08"]["r2"]
    comb_cov = reg_summary["comb08"]["empirical_coverage"]
    clf_f1 = best_clf_metrics["macro_f1"]

    gate_results = {
        "comb08_r2": comb_r2 >= QUALITY_GATES["comb08_r2_min"],
        "comb08_conformal_coverage": comb_cov >= QUALITY_GATES["comb08_conformal_coverage_min"],
        "ghg_macro_f1": clf_f1 >= QUALITY_GATES["ghg_macro_f1_min"],
    }
    all_passed = all(gate_results.values())

    metrics_payload = {
        "run_id": run_id,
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
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Exported unified models/metrics.json (all_gates_passed=%s).", all_passed)

    # 5. Persist metrics & drift audit to local PostgreSQL if available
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

    if not all_passed:
        raise RuntimeError(f"ML Quality Gate FAILED: {gate_results}")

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