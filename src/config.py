"""Centralized configuration and strict zero-leakage feature contracts for EcoDrive-ML."""

from pathlib import Path

# Project paths (resolved relative to repository root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Official EPA consolidated all-model-years dataset (1984-2026, 84 columns)
EPA_VEHICLES_ZIP_URL = "https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip"
RAW_ZIP_PATH = RAW_DIR / "vehicles.csv.zip"
RAW_CSV_PATH = RAW_DIR / "vehicles.csv"

# Curated Parquet outputs (synced to Hugging Face Hub Dataset repo)
RAW_PARQUET_PATH = PROCESSED_DIR / "raw_epa_vehicles.parquet"
FEATURES_PARQUET_PATH = PROCESSED_DIR / "ml_features.parquet"

# Modeling window & strict temporal split (prevents future leakage)
MIN_YEAR = 2008
MAX_YEAR = 2026
TRAIN_END_YEAR = 2023  # Train: 2008-2023 | Out-of-time Test: 2024-2026
RANDOM_STATE = 42

# Strict zero-leakage feature contracts (physical & engineering specs ONLY)
NUMERIC_FEATURES: list[str] = [
    "displ",
    "cylinders",
    "displ_per_cyl",
    "gear_count",
    "is_turbo",
    "is_supercharged",
    "has_start_stop",
    "is_dual_fuel",
    "is_ev_or_phev",
    "has_ev_motor",
    "charge240",
    "years_since_2008",
]

CATEGORICAL_FEATURES: list[str] = [
    "make",
    "vclass",
    "drive_clean",
    "fuel_primary",
    "trans_type",
]

ALL_MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns strictly forbidden as model inputs (targets or mathematically derived from targets)
FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "city08",
    "highway08",
    "comb08",
    "city08U",
    "highway08U",
    "comb08U",
    "cityA08",
    "highwayA08",
    "combA08",
    "co2",
    "co2_tailpipe_gpm",
    "co2TailpipeGpm",
    "co2TailpipeAGpm",
    "barrels08",
    "barrelsA08",
    "fuelCost08",
    "fuelCostA08",
    "youSaveSpend",
    "ghg_score",
    "ghgScore",
    "fe_score",
    "feScore",
    "ghg_tier",
}

# Regression & classification target column names
REGRESSION_TARGETS: list[str] = ["city08", "comb08", "co2_tailpipe_gpm"]
CLASSIFICATION_TARGET = "ghg_tier"
GHG_TIER_LABELS: list[str] = ["Low", "Moderate", "Green Leader"]