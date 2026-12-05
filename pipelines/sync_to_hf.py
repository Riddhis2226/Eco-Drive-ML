"""Sync curated local PostgreSQL tables to the Hugging Face Hub Dataset deployment store."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi

from src.config import PROCESSED_DIR
from src.db import get_pg_engine, read_table_from_pg

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TABLES_TO_SYNC: list[str] = ["raw_epa_vehicles", "ml_features"]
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


def sync_postgres_to_hf_dataset(
    repo_id: str | None = None,
    token: str | None = None,
    export_dir: Path = PROCESSED_DIR,
) -> None:
    """Export PostgreSQL tables to Parquet and push them in one atomic Hugging Face commit."""
    target_repo = repo_id or os.getenv("HF_DATASET_REPO")
    hf_token = token or os.getenv("HF_TOKEN")
    if not target_repo or not hf_token:
        raise ValueError("Both HF_DATASET_REPO and HF_TOKEN must be set in .env to sync.")

    export_dir.mkdir(parents=True, exist_ok=True)
    engine = get_pg_engine()

    operations: list[CommitOperationAdd] = []
    row_summary: list[str] = []
    for table in TABLES_TO_SYNC:
        df = read_table_from_pg(table, engine=engine)
        parquet_path = export_dir / f"{table}.parquet"
        df.to_parquet(parquet_path, index=False)
        operations.append(
            CommitOperationAdd(
                path_in_repo=parquet_path.name,
                path_or_fileobj=str(parquet_path),
            )
        )
        row_summary.append(f"{table}={len(df)}")
        logger.info("Exported %s (%d rows) from PostgreSQL.", parquet_path.name, len(df))

    api = HfApi(token=hf_token)
    _with_retry(lambda: api.create_repo(repo_id=target_repo, repo_type="dataset", exist_ok=True))

    commit_msg = f"Sync PostgreSQL tables ({', '.join(row_summary)})"
    _with_retry(
        lambda: api.create_commit(
            repo_id=target_repo,
            repo_type="dataset",
            operations=operations,
            commit_message=commit_msg,
        )
    )
    logger.info("Synced %s to hf://datasets/%s", ", ".join(row_summary), target_repo)


if __name__ == "__main__":
    sync_postgres_to_hf_dataset()