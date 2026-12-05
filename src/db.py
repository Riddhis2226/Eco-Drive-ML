"""Database utilities: local PostgreSQL (SQLAlchemy) + cloud Hugging Face Dataset loader."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.config import FEATURES_PARQUET_PATH

load_dotenv()
logger = logging.getLogger(__name__)


def get_pg_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for the local PostgreSQL database."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        raise ValueError(
            "DATABASE_URL is not set. Add it to your local .env file "
            "(see .env.example for the expected format)."
        )
    return create_engine(url, pool_pre_ping=True)


def init_schema(schema_path: Path, engine: Engine | None = None) -> None:
    """Execute DDL statements from sql/schema.sql against PostgreSQL."""
    sql_text = schema_path.read_text(encoding="utf-8")
    eng = engine or get_pg_engine()
    with eng.begin() as conn:
        for stmt in sql_text.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(text(cleaned))


def write_dataframe_to_pg(
    df: pd.DataFrame,
    table_name: str,
    engine: Engine | None = None,
    if_exists: str = "replace",
) -> int:
    """Write a pandas DataFrame into a PostgreSQL table and return row count."""
    eng = engine or get_pg_engine()
    df.to_sql(
        name=table_name,
        con=eng,
        if_exists=if_exists,
        index=False,
        chunksize=2000,
        method="multi",
    )
    return len(df)


def read_table_from_pg(table_name: str, engine: Engine | None = None) -> pd.DataFrame:
    """Read a full table from local PostgreSQL into a pandas DataFrame."""
    eng = engine or get_pg_engine()
    with eng.connect() as conn:
        return pd.read_sql_table(table_name, con=conn)


def load_features_dataset(prefer_postgres: bool = True) -> pd.DataFrame:
    """Load ml_features from PostgreSQL (local), local Parquet, or Hugging Face Hub Dataset.

    Resolution order:
    1. Local PostgreSQL (when prefer_postgres=True and DATABASE_URL is configured)
    2. Local processed Parquet file (data/processed/ml_features.parquet)
    3. Hugging Face Hub Dataset repo (for GitHub Actions CI/CT & Hugging Face Spaces)
    """
    if prefer_postgres and os.getenv("DATABASE_URL"):
        try:
            return read_table_from_pg("ml_features")
        except (SQLAlchemyError, OSError, ValueError) as exc:
            logger.warning("PostgreSQL unavailable (%s); falling back to Parquet/HF Hub.", exc)

    if FEATURES_PARQUET_PATH.exists():
        return pd.read_parquet(FEATURES_PARQUET_PATH)

    repo_id = os.getenv("HF_DATASET_REPO")
    if not repo_id:
        raise FileNotFoundError(
            "Could not load ml_features from PostgreSQL, local Parquet, or HF_DATASET_REPO."
        )

    token = os.getenv("HF_TOKEN")
    local_file = hf_hub_download(
        repo_id=repo_id,
        filename="ml_features.parquet",
        repo_type="dataset",
        token=token,
    )
    return pd.read_parquet(local_file)