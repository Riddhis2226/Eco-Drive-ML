"""Unit tests for EcoDrive-ML feature engineering and zero-leakage contracts."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.config import ALL_MODEL_FEATURES, FORBIDDEN_LEAKAGE_COLUMNS
from src.features import (
    assert_zero_leakage,
    build_feature_table,
    map_ghg_tier,
    normalize_drive,
    parse_transmission,
)


def _sample_raw_df() -> pd.DataFrame:
    """Create a minimal synthetic EPA raw DataFrame covering ICE, Hybrid, and EV rows."""
    return pd.DataFrame(
        [
            {
                "vehicle_id": 1001,
                "year": 2010,
                "make": "Honda",
                "model": "Civic",
                "base_model": "Civic",
                "vclass": "Compact Cars",
                "drive": "Front-Wheel Drive",
                "trany": "Manual 5-spd",
                "fuel_type": "Regular",
                "fuel_type1": "Regular Gasoline",
                "fuel_type2": None,
                "atv_type": None,
                "displ": 1.8,
                "cylinders": 4.0,
                "t_charger": None,
                "s_charger": None,
                "start_stop": "N",
                "ev_motor": None,
                "phev_blended": False,
                "charge240": 0.0,
                "range_a": None,
                "city08": 26.0,
                "highway08": 34.0,
                "comb08": 29.0,
                "co2_tailpipe_gpm": 306.0,
                "ghg_score": pd.NA,
                "fe_score": pd.NA,
            },
            {
                "vehicle_id": 1002,
                "year": 2024,
                "make": "Toyota",
                "model": "Prius Prime",
                "base_model": "Prius",
                "vclass": "Midsize Cars",
                "drive": "Front-Wheel Drive",
                "trany": "Automatic (variable gear ratios)",
                "fuel_type": "Regular Gas and Electricity",
                "fuel_type1": "Regular Gasoline",
                "fuel_type2": "Electricity",
                "atv_type": "Plug-in Hybrid",
                "displ": 2.0,
                "cylinders": 4.0,
                "t_charger": None,
                "s_charger": None,
                "start_stop": "Y",
                "ev_motor": "120 kW AC",
                "phev_blended": True,
                "charge240": 4.0,
                "range_a": "44",
                "city08": 53.0,
                "highway08": 51.0,
                "comb08": 52.0,
                "co2_tailpipe_gpm": 89.0,
                "ghg_score": 10,
                "fe_score": 10,
            },
            {
                "vehicle_id": 1003,
                "year": 2025,
                "make": "Tesla",
                "model": "Model 3 Long Range AWD",
                "base_model": "Model 3",
                "vclass": "Midsize Cars",
                "drive": "All-Wheel Drive",
                "trany": "Automatic (A1)",
                "fuel_type": "Electricity",
                "fuel_type1": "Electricity",
                "fuel_type2": None,
                "atv_type": "EV",
                "displ": None,
                "cylinders": None,
                "t_charger": None,
                "s_charger": None,
                "start_stop": "N",
                "ev_motor": "258 kW Dual Motor",
                "phev_blended": False,
                "charge240": 10.0,
                "range_a": None,
                "city08": 134.0,
                "highway08": 126.0,
                "comb08": 130.0,
                "co2_tailpipe_gpm": 0.0,
                "ghg_score": 10,
                "fe_score": 10,
            },
        ]
    )


def test_zero_leakage_contract_passes_for_model_features() -> None:
    """ALL_MODEL_FEATURES must never overlap with target or derived MPG/CO2 columns."""
    assert_zero_leakage(ALL_MODEL_FEATURES)
    assert set(ALL_MODEL_FEATURES).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)


def test_zero_leakage_contract_blocks_derived_columns() -> None:
    """Passing a derived MPG or CO2 column must raise ValueError."""
    with pytest.raises(ValueError, match="Target leakage detected"):
        assert_zero_leakage(["displ", "cylinders", "comb08"])


@pytest.mark.parametrize(
    ("raw_trany", "expected_type", "expected_gears"),
    [
        ("Automatic (S8)", "Automatic", 8.0),
        ("Automatic (variable gear ratios)", "CVT", None),
        ("Automatic (AM-S7)", "Dual-Clutch", 7.0),
        ("Manual 6-spd", "Manual", 6.0),
        ("Automatic (A1)", "Direct-Drive", 1.0),
    ],
)
def test_parse_transmission(
    raw_trany: str,
    expected_type: str,
    expected_gears: float | None,
) -> None:
    """Verify transmission parser extracts type and gear count cleanly."""
    t_type, gears = parse_transmission(raw_trany)
    assert t_type == expected_type
    if expected_gears is None:
        assert math.isnan(gears)
    else:
        assert gears == expected_gears


def test_normalize_drive_and_ghg_tier() -> None:
    """Verify drivetrain consolidation and 3-class GHG tier boundaries."""
    assert normalize_drive("All-Wheel Drive") == "AWD_4WD"
    assert normalize_drive("Front-Wheel Drive") == "FWD"
    assert map_ghg_tier(3) == "Low"
    assert map_ghg_tier(6) == "Moderate"
    assert map_ghg_tier(9) == "Green Leader"
    assert map_ghg_tier(-1) is None
    assert map_ghg_tier(None) is None


def test_build_feature_table_preserves_ev_and_temporal_split() -> None:
    """Verify EV rows (0 displ/cyl) are kept and temporal split is strictly enforced."""
    features = build_feature_table(_sample_raw_df())
    assert len(features) == 3

    # Temporal split: 2010 -> train, 2024/2025 -> test
    assert features.loc[features["vehicle_id"] == 1001, "split_set"].item() == "train"
    assert features.loc[features["vehicle_id"] == 1002, "split_set"].item() == "test"
    assert features.loc[features["vehicle_id"] == 1003, "split_set"].item() == "test"

    # EV physics & dual-fuel flags
    ev_row = features.loc[features["vehicle_id"] == 1003].iloc[0]
    assert ev_row["displ"] == 0.0
    assert ev_row["displ_per_cyl"] == 0.0
    assert ev_row["is_ev_or_phev"] == 1
    assert ev_row["trans_type"] == "Direct-Drive"

    phev_row = features.loc[features["vehicle_id"] == 1002].iloc[0]
    assert phev_row["is_dual_fuel"] == 1
    assert phev_row["has_start_stop"] == 1
    assert phev_row["ghg_tier"] == "Green Leader"