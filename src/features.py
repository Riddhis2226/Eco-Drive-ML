"""Domain-informed, leakage-free feature engineering for EcoDrive-ML."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import (
    ALL_MODEL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    MIN_YEAR,
    TRAIN_END_YEAR,
)


def parse_transmission(trany: str | float | None) -> tuple[str, float]:
    """Parse EPA transmission string into (trans_type, gear_count).

    Examples:
        "Automatic (S8)" -> ("Automatic", 8.0)
        "Automatic (variable gear ratios)" -> ("CVT", np.nan)
        "Automatic (A1)" -> ("Direct-Drive", 1.0)
        "Manual 6-spd" -> ("Manual", 6.0)
        "Automatic (AM-S7)" -> ("Dual-Clutch", 7.0)
    """
    if not isinstance(trany, str) or not trany.strip():
        return ("Unknown", np.nan)

    text = trany.strip()
    lower = text.lower()

    gear_match = re.search(r"(\d+)\s*-?\s*spd|\([a-z\-]*(\d+)\)", lower)
    gears = float(gear_match.group(1) or gear_match.group(2)) if gear_match else np.nan

    if "variable" in lower or "cvt" in lower:
        return ("CVT", np.nan)
    if "am-" in lower or "(am" in lower:
        return ("Dual-Clutch", gears)
    if "manual" in lower:
        return ("Manual", gears)
    if gears == 1.0 or "a1" in lower:
        return ("Direct-Drive", 1.0)
    if "auto" in lower:
        return ("Automatic", gears)
    return ("Other", gears)


def normalize_drive(drive: str | float | None) -> str:
    """Consolidate EPA drive strings into 4 clean drivetrain categories."""
    if not isinstance(drive, str) or not drive.strip():
        return "Unknown"
    lower = drive.lower()
    if "front-wheel" in lower:
        return "FWD"
    if "rear-wheel" in lower:
        return "RWD"
    if "all-wheel" in lower or "4-wheel" in lower or "4wd" in lower:
        return "AWD_4WD"
    if "2-wheel" in lower:
        return "2WD"
    return "Other"


def map_ghg_tier(ghg_score: float | int | None) -> str | None:
    """Map EPA 1-10 Greenhouse Gas Score into 3 ordered classification tiers.

    - 1-4  -> Low
    - 5-7  -> Moderate
    - 8-10 -> Green Leader
    """
    if pd.isna(ghg_score):
        return None
    score = int(ghg_score)
    if score <= 0:
        return None
    if score <= 4:
        return "Low"
    if score <= 7:
        return "Moderate"
    return "Green Leader"


def assert_zero_leakage(feature_columns: list[str] | set[str]) -> None:
    """Raise ValueError if any target or target-derived column appears in features."""
    leaked = set(feature_columns) & FORBIDDEN_LEAKAGE_COLUMNS
    if leaked:
        raise ValueError(f"Target leakage detected in model features: {sorted(leaked)}")


def build_feature_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw EPA vehicles into the strict zero-leakage ml_features table."""
    assert_zero_leakage(ALL_MODEL_FEATURES)
    df = raw_df.copy()

    # Keep rows with valid core targets
    df = df.dropna(subset=["city08", "highway08", "comb08"]).copy()
    df = df.loc[(df["city08"] > 0) & (df["comb08"] > 0)].copy()

    # Parse transmission into type + numeric gear count
    parsed_trany = df["trany"].apply(parse_transmission)
    df["trans_type"] = parsed_trany.str[0]
    df["gear_count"] = parsed_trany.str[1]

    # Clean categorical engineering descriptors
    df["drive_clean"] = df["drive"].apply(normalize_drive)
    df["fuel_primary"] = df["fuel_type1"].fillna("Unknown").astype(str).str.strip()
    df["make"] = df["make"].fillna("Unknown").astype(str).str.strip()
    df["base_model"] = (
        df["base_model"].fillna(df["model"]).fillna("Unknown").astype(str).str.strip()
    )
    df["vclass"] = df["vclass"].fillna("Unknown").astype(str).str.strip()

    # Physics & powertrain flags
    df["displ"] = pd.to_numeric(df["displ"], errors="coerce").fillna(0.0)
    df["cylinders"] = pd.to_numeric(df["cylinders"], errors="coerce").fillna(0.0)
    df["displ_per_cyl"] = np.where(df["cylinders"] > 0, df["displ"] / df["cylinders"], 0.0)

    df["is_turbo"] = (df["t_charger"].fillna("").astype(str).str.upper() == "T").astype(int)
    df["is_supercharged"] = (df["s_charger"].fillna("").astype(str).str.upper() == "S").astype(int)
    df["has_start_stop"] = (df["start_stop"].fillna("").astype(str).str.upper() == "Y").astype(int)
    df["is_dual_fuel"] = (df["fuel_type2"].fillna("").astype(str).str.strip() != "").astype(int)

    atv_lower = df["atv_type"].fillna("").astype(str).str.lower()
    fuel_lower = df["fuel_primary"].str.lower()
    df["is_ev_or_phev"] = (
        atv_lower.str.contains("ev|plug-in|hybrid", regex=True)
        | fuel_lower.str.contains("electricity", regex=False)
    ).astype(int)
    df["has_ev_motor"] = (df["ev_motor"].fillna("").astype(str).str.strip() != "").astype(int)
    df["charge240"] = pd.to_numeric(df["charge240"], errors="coerce").fillna(0.0)
    df["years_since_2008"] = df["year"].astype(int) - MIN_YEAR

    # Strict temporal split assignment (2008-2023 train vs 2024-2026 out-of-time test)
    df["split_set"] = np.where(df["year"] <= TRAIN_END_YEAR, "train", "test")

    # Clean targets
    df["co2_tailpipe_gpm"] = pd.to_numeric(df["co2_tailpipe_gpm"], errors="coerce")
    df["ghg_tier"] = df["ghg_score"].apply(map_ghg_tier)

    output_columns = [
        "vehicle_id",
        "year",
        "make",
        "base_model",
        "vclass",
        "drive_clean",
        "fuel_primary",
        "trans_type",
        "gear_count",
        "displ",
        "cylinders",
        "displ_per_cyl",
        "is_turbo",
        "is_supercharged",
        "has_start_stop",
        "is_dual_fuel",
        "is_ev_or_phev",
        "has_ev_motor",
        "charge240",
        "years_since_2008",
        "split_set",
        "city08",
        "highway08",
        "comb08",
        "co2_tailpipe_gpm",
        "ghg_score",
        "ghg_tier",
    ]
    return df[output_columns].reset_index(drop=True)