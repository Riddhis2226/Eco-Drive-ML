"""Automated EPA vehicles.csv.zip ingestion and schema normalization (2008-2026)."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import (
    EPA_VEHICLES_ZIP_URL,
    MAX_YEAR,
    MIN_YEAR,
    RAW_CSV_PATH,
    RAW_DIR,
    RAW_ZIP_PATH,
)

logger = logging.getLogger(__name__)

# Column rename map from EPA raw CSV to clean snake_case PostgreSQL schema
EPA_COLUMN_MAP: dict[str, str] = {
    "id": "vehicle_id",
    "year": "year",
    "make": "make",
    "model": "model",
    "baseModel": "base_model",
    "VClass": "vclass",
    "drive": "drive",
    "trany": "trany",
    "fuelType": "fuel_type",
    "fuelType1": "fuel_type1",
    "fuelType2": "fuel_type2",
    "atvType": "atv_type",
    "displ": "displ",
    "cylinders": "cylinders",
    "tCharger": "t_charger",
    "sCharger": "s_charger",
    "startStop": "start_stop",
    "evMotor": "ev_motor",
    "phevBlended": "phev_blended",
    "charge240": "charge240",
    "rangeA": "range_a",
    "city08": "city08",
    "highway08": "highway08",
    "comb08": "comb08",
    "co2TailpipeGpm": "co2_tailpipe_gpm",
    "ghgScore": "ghg_score",
    "feScore": "fe_score",
}

REQUIRED_RAW_COLUMNS: set[str] = {
    "id",
    "year",
    "make",
    "model",
    "VClass",
    "drive",
    "trany",
    "fuelType1",
    "displ",
    "cylinders",
    "city08",
    "highway08",
    "comb08",
    "co2TailpipeGpm",
    "ghgScore",
}


def download_epa_vehicles_zip(
    url: str = EPA_VEHICLES_ZIP_URL,
    dest_zip: Path = RAW_ZIP_PATH,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Download the official EPA vehicles.csv.zip archive into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if dest_zip.exists() and not force:
        logger.info("Using cached archive at %s", dest_zip)
        return dest_zip

    logger.info("Downloading EPA vehicles dataset from %s", url)
    headers = {"User-Agent": "EcoDrive-ML-DataPipeline/1.0"}
    response = requests.get(url, headers=headers, timeout=timeout, stream=True)
    response.raise_for_status()

    with dest_zip.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=65_536):
            if chunk:
                handle.write(chunk)
    return dest_zip


def extract_vehicles_csv(
    zip_path: Path = RAW_ZIP_PATH,
    output_dir: Path = RAW_DIR,
) -> Path:
    """Extract vehicles.csv from the downloaded EPA ZIP archive."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise FileNotFoundError(f"No CSV file found inside {zip_path}")
        archive.extract(csv_members[0], path=output_dir)
        extracted = output_dir / csv_members[0]
        if extracted != RAW_CSV_PATH:
            extracted.replace(RAW_CSV_PATH)
    return RAW_CSV_PATH


def load_and_filter_raw_epa(
    csv_path: Path = RAW_CSV_PATH,
    min_year: int = MIN_YEAR,
    max_year: int = MAX_YEAR,
) -> pd.DataFrame:
    """Load vehicles.csv, validate required columns, filter years, and normalize schema."""
    df = pd.read_csv(csv_path, low_memory=False)
    missing = REQUIRED_RAW_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"EPA CSV is missing required columns: {sorted(missing)}")

    filtered = df.loc[(df["year"] >= min_year) & (df["year"] <= max_year)].copy()
    selected_cols = [col for col in EPA_COLUMN_MAP if col in filtered.columns]
    clean = filtered[selected_cols].rename(columns=EPA_COLUMN_MAP)

    # Normalize EPA sentinel values (-1 means unavailable in ghgScore/feScore)
    for score_col in ("ghg_score", "fe_score"):
        if score_col in clean.columns:
            clean[score_col] = pd.to_numeric(clean[score_col], errors="coerce")
            clean.loc[clean[score_col] < 0, score_col] = pd.NA
            clean[score_col] = clean[score_col].astype("Int64")

    if "phev_blended" in clean.columns:
        clean["phev_blended"] = clean["phev_blended"].astype(bool)

    clean = clean.drop_duplicates(subset=["vehicle_id"]).reset_index(drop=True)
    logger.info(
        "Loaded %d EPA vehicles (%d-%d) across %d columns.",
        len(clean),
        int(clean["year"].min()),
        int(clean["year"].max()),
        clean.shape[1],
    )
    return clean