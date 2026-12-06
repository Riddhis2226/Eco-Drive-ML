"""Sync curated Parquet tables & trained ML models to Hugging Face Hub Dataset store."""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi

from src.config import MODELS_DIR, PROCESSED_DIR
from src.db import get_pg_engine, read_table_from_pg

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PG_TABLES: list[str] = ["raw_epa_vehicles", "ml_features"]
PARQUET_ARTIFACTS: list[str] = [
    "raw_epa_vehicles.parquet",
    "ml_features.parquet",
    "drift_audit.parquet",
    "umap_clusters.parquet",
    "top_anomalies.parquet",
]
MODEL_ARTIFACTS: list[str] = [
    "conformal_comb08.joblib",
    "conformal_city08.joblib",
    "conformal_co2_tailpipe_gpm.joblib",
    "champion_comb08.joblib",
    "champion_ghg_classifier.joblib",
    "metrics.json",
]

T = TypeVar("T")


def _with_retry(func: Callable[[], T], attempts: int = 5, base_delay: float = 2.0) -> T:
    """Retry transient TLS/socket resets (e.g., WinError 10054) with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_transient = any(
                token in msg
                for token in ("10054", "connecterror", "connection", "timed out", "eof", "ssl")
            )
            if not is_transient or attempt == attempts:
                raise
            wait_s = base_delay * (2 ** (attempt - 1))
            logger.warning(
                "Transient network error (%s). Retrying in %.1fs (attempt %d/%d)...",
                exc,
                wait_s,
                attempt,
                attempts,
            )
            time.sleep(wait_s)
    raise RuntimeError("Retry loop exhausted unexpectedly") from last_exc


def sync_artifacts_to_hf(
    repo_id: str | None = None,
    token: str | None = None,
    from_postgres: bool = True,
    export_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> None:
    """Export PostgreSQL tables (if local) and push Parquets + models in one atomic HF commit."""
    target_repo = repo_id or os.getenv("HF_DATASET_REPO", "RS2226/eco_drive_ml-metadata")
    hf_token = token or os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN must be set in .env or environment variables to sync.")

    export_dir.mkdir(parents=True, exist_ok=True)

    if from_postgres and os.getenv("DATABASE_URL"):
        engine = get_pg_engine()
        for table in PG_TABLES:
            df = read_table_from_pg(table, engine=engine)
            out_path = export_dir / f"{table}.parquet"
            df.to_parquet(out_path, index=False)
            logger.info("Exported %s (%d rows) from PostgreSQL.", out_path.name, len(df))

    operations: list[CommitOperationAdd] = []
    uploaded_names: list[str] = []

    for fname in PARQUET_ARTIFACTS:
        fpath = export_dir / fname
        if fpath.exists():
            operations.append(CommitOperationAdd(path_in_repo=fname, path_or_fileobj=str(fpath)))
            uploaded_names.append(fname)

    for fname in MODEL_ARTIFACTS:
        fpath = models_dir / fname
        if fpath.exists():
            operations.append(
                CommitOperationAdd(path_in_repo=f"models/{fname}", path_or_fileobj=str(fpath))
            )
            uploaded_names.append(f"models/{fname}")

    if not operations:
        raise FileNotFoundError("No Parquet or model artifacts found to upload.")

    api = HfApi(token=hf_token)
    _with_retry(lambda: api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True))

    commit_msg = f"Sync {len(operations)} EcoDrive-ML artifacts ({', '.join(uploaded_names[:4])}...)"
    _with_retry(
        lambda: api.create_commit(
            repo_id=target_repo,
            repo_type="dataset",
            operations=operations,
            commit_message=commit_msg,
        )
    )
    logger.info("Synced %d artifacts to hf://datasets/%s", len(operations), target_repo)


def main() -> None:
    """CLI entrypoint for Hugging Face Dataset artifact synchronization."""
    parser = argparse.ArgumentParser(description="Sync EcoDrive-ML Parquets & models to HF Hub.")
    parser.add_argument(
        "--from-parquet",
        action="store_true",
        help="Upload local Parquet + model files directly without querying PostgreSQL (CI mode)",
    )
    args = parser.parse_args()
    sync_artifacts_to_hf(from_postgres=not args.from_parquet)


if __name__ == "__main__":
    main()