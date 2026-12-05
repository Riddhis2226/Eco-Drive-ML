"""Automated Phase 1 Data Pipeline: EPA vehicles.csv.zip -> PostgreSQL + Parquet."""

from __future__ import annotations

import argparse
import logging
import os

from src.config import FEATURES_PARQUET_PATH, PROCESSED_DIR, PROJECT_ROOT, RAW_PARQUET_PATH
from src.db import get_pg_engine, init_schema, write_dataframe_to_pg
from src.features import build_feature_table
from src.ingest import download_epa_vehicles_zip, extract_vehicles_csv, load_and_filter_raw_epa

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_data_pipeline(force_download: bool = False, skip_postgres: bool = False) -> None:
    """Download EPA data, engineer features, save Parquet, and load local PostgreSQL."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = download_epa_vehicles_zip(force=force_download)
    csv_path = extract_vehicles_csv(zip_path=zip_path)

    raw_df = load_and_filter_raw_epa(csv_path=csv_path)
    features_df = build_feature_table(raw_df)

    raw_df.to_parquet(RAW_PARQUET_PATH, index=False)
    features_df.to_parquet(FEATURES_PARQUET_PATH, index=False)
    logger.info(
        "Saved Parquet snapshots: %s (%d rows) and %s (%d rows).",
        RAW_PARQUET_PATH.name,
        len(raw_df),
        FEATURES_PARQUET_PATH.name,
        len(features_df),
    )

    if skip_postgres or not os.getenv("DATABASE_URL"):
        logger.info("Skipping PostgreSQL load (skip_postgres=%s or DATABASE_URL unset).", skip_postgres)
        return

    engine = get_pg_engine()
    schema_path = PROJECT_ROOT / "sql" / "schema.sql"
    if schema_path.exists():
        init_schema(schema_path=schema_path, engine=engine)

    n_raw = write_dataframe_to_pg(raw_df, "raw_epa_vehicles", engine=engine, if_exists="replace")
    n_feat = write_dataframe_to_pg(features_df, "ml_features", engine=engine, if_exists="replace")
    logger.info("Loaded PostgreSQL tables: raw_epa_vehicles=%d, ml_features=%d.", n_raw, n_feat)


def main() -> None:
    """CLI entrypoint for automated data pipeline execution."""
    parser = argparse.ArgumentParser(description="Run EcoDrive-ML EPA data pipeline.")
    parser.add_argument("--force-download", action="store_true", help="Re-download vehicles.csv.zip")
    parser.add_argument("--skip-postgres", action="store_true", help="Save Parquet only without PostgreSQL")
    args = parser.parse_args()
    run_data_pipeline(force_download=args.force_download, skip_postgres=args.skip_postgres)


if __name__ == "__main__":
    main()