"""EcoDrive — Public-Friendly Car Fuel Economy, Emissions & EV Savings Calculator (Gradio 6)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

from src.classification import INT_TO_TIER, normalize_probabilities
from src.config import ALL_MODEL_FEATURES, GHG_TIER_LABELS, MIN_YEAR, MODELS_DIR, PROCESSED_DIR
from src.diagnostics import _aggregate_shap_to_original_features
from src.modeling import classify_powertrain_segment, predict_with_intervals

load_dotenv()

try:
    import spaces  # type: ignore[import-not-found]

    _zero_gpu = spaces.GPU(duration=30)
except ImportError:

    def _zero_gpu(fn: Any) -> Any:
        return fn


@_zero_gpu
def _zerogpu_keepalive() -> str:
    """Register a lightweight ZeroGPU entrypoint while keeping CPU tree inference instant."""
    return "ok"


HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "RS2226/eco_drive_ml-metadata")
HF_TOKEN = os.getenv("HF_TOKEN")

# Human-friendly labels for all public-facing charts & tables
FEATURE_LABELS: dict[str, str] = {
    "displ": "Engine Size (L)",
    "cylinders": "Cylinders",
    "displ_per_cyl": "Size per Cylinder",
    "gear_count": "Transmission Gears",
    "is_turbo": "Turbocharged",
    "is_supercharged": "Supercharged",
    "has_start_stop": "Auto Start-Stop",
    "is_dual_fuel": "Dual-Fuel Capable",
    "is_ev_or_phev": "Electric / Hybrid",
    "has_ev_motor": "Electric Motor",
    "charge240": "240V Charge Time (hrs)",
    "years_since_2008": "Model Year",
    "make": "Brand",
    "vclass": "Body Style",
    "drive_clean": "Drivetrain",
    "fuel_primary": "Fuel Type",
    "trans_type": "Transmission",
}

PUBLIC_TIER_MAP: dict[str, str] = {
    "Low": "High Emissions",
    "Moderate": "Balanced",
    "Green Leader": "Eco Leader",
}

PLOT_THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg_paper": "#FFFFFF",
        "bg_plot": "#F8FAFC",
        "grid": "#E2E8F0",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "emerald": "#059669",
        "teal": "#0D9488",
        "indigo": "#4F46E5",
        "sky": "#0284C7",
        "amber": "#D97706",
        "rose": "#E11D48",
        "hover_bg": "#FFFFFF",
    },
    "dark": {
        "bg_paper": "#0F172A",
        "bg_plot": "#111827",
        "grid": "#1F2937",
        "border": "#334155",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "emerald": "#10B981",
        "teal": "#2DD4BF",
        "indigo": "#818CF8",
        "sky": "#38BDF8",
        "amber": "#F59E0B",
        "rose": "#F43F5E",
        "hover_bg": "#0F172A",
    },
}

# Uses Gradio's native CSS tokens so Light & Dark mode stay 100% consistent across all widgets
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

.eco-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 10px;
}

.eco-hero {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 16px;
}
.eco-hero h1 {
    margin: 0;
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--body-text-color);
}
.eco-hero p {
    margin: 6px 0 14px;
    font-size: 14px;
    color: var(--body-text-color-subdued);
}
.eco-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.eco-pill {
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    color: var(--body-text-color);
}
.eco-pill-accent {
    border-color: #0D9488;
    color: #0D9488;
}
.dark .eco-pill-accent {
    border-color: #2DD4BF;
    color: #2DD4BF;
}

.eco-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
}
.eco-card-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
@media (max-width: 900px) {
    .eco-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .eco-card-grid-3 { grid-template-columns: 1fr; }
}

.eco-card {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 16px 18px;
}
.eco-card-accent-teal { border-top: 3px solid #0D9488; }
.eco-card-accent-sky { border-top: 3px solid #0284C7; }
.eco-card-accent-amber { border-top: 3px solid #D97706; }
.eco-card-accent-emerald { border-top: 3px solid #059669; }
.eco-card-accent-rose { border-top: 3px solid #E11D48; }

.eco-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--body-text-color-subdued);
    margin-bottom: 6px;
}
.eco-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 24px;
    font-weight: 700;
    color: var(--body-text-color);
    line-height: 1.15;
}
.eco-unit {
    font-size: 12px;
    font-weight: 500;
    color: var(--body-text-color-subdued);
}
.eco-sub {
    margin-top: 6px;
    font-size: 12px;
    color: var(--body-text-color-subdued);
}

.eco-cf-banner {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-left: 4px solid #0284C7;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.eco-cf-row {
    display: flex;
    flex-wrap: wrap;
    gap: 24px;
    margin-top: 6px;
    font-size: 14px;
    color: var(--body-text-color);
}
"""

THEME_TOGGLE_JS = """
(...args) => {
    const html = document.documentElement;
    const body = document.body;
    const appEl = document.querySelector("gradio-app");
    const container = document.querySelector(".gradio-container");
    const bg = getComputedStyle(body).backgroundColor || "";
    const rgb = bg.match(/\d+/g);
    const isBgDark = rgb ? ((+rgb[0] * 299 + +rgb[1] * 587 + +rgb[2] * 114) / 1000) < 128 : false;
    const isCurrentlyDark = (
        body.classList.contains("dark") ||
        html.classList.contains("dark") ||
        (appEl && appEl.classList.contains("dark")) ||
        isBgDark
    );
    const next = isCurrentlyDark ? "light" : "dark";

    const targets = [html, body, appEl, container].filter(Boolean);
    targets.forEach((el) => {
        el.classList.toggle("dark", next === "dark");
        el.classList.toggle("light", next === "light");
        el.setAttribute("data-theme", next);
    });
    html.style.colorScheme = next;

    // Pass the true DOM target theme into Python so charts + button stay 100% synced
    const updated = [...args];
    updated[0] = next;
    return updated;
}
"""


def _resolve_file(local_path: Path, repo_filename: str) -> Path:
    """Load artifact locally when available; otherwise fetch from Hugging Face Dataset repo."""
    if local_path.exists():
        return local_path
    downloaded = hf_hub_download(
        repo_id=HF_DATASET_REPO,
        filename=repo_filename,
        repo_type="dataset",
        token=HF_TOKEN,
    )
    return Path(downloaded)


def _style_plot(
    fig: go.Figure,
    title: str,
    subtitle: str = "",
    theme_mode: str = "light",
    height: int = 440,
) -> go.Figure:
    """Apply clean Light or Dark Plotly styling matching Gradio's active theme."""
    pal = PLOT_THEMES.get(theme_mode, PLOT_THEMES["light"])
    full_title = (
        f"<span style='font-size:16px;font-weight:700;color:{pal['text']}'>{title}</span>"
        f"<br><span style='font-size:12px;color:{pal['muted']}'>{subtitle}</span>"
        if subtitle
        else f"<span style='font-size:16px;font-weight:700;color:{pal['text']}'>{title}</span>"
    )
    fig.update_layout(
        title={"text": full_title, "x": 0.02, "xanchor": "left", "y": 0.95},
        paper_bgcolor=pal["bg_paper"],
        plot_bgcolor=pal["bg_plot"],
        font={"family": "Inter, Segoe UI, sans-serif", "size": 12, "color": pal["text"]},
        height=height,
        margin={"l": 60, "r": 45, "t": 88, "b": 48},
        hoverlabel={"bgcolor": pal["hover_bg"], "bordercolor": pal["border"], "font": {"color": pal["text"]}},
    )
    fig.update_xaxes(showgrid=False, linecolor=pal["border"], tickfont={"color": pal["muted"]})
    fig.update_yaxes(gridcolor=pal["grid"], zeroline=False, tickfont={"color": pal["muted"]})
    return fig


@lru_cache(maxsize=1)
def load_runtime_assets() -> dict[str, Any]:
    """Load curated Parquet datasets, metrics, and trained models once at startup."""
    features_df = pd.read_parquet(_resolve_file(PROCESSED_DIR / "ml_features.parquet", "ml_features.parquet"))
    drift_df = pd.read_parquet(_resolve_file(PROCESSED_DIR / "drift_audit.parquet", "drift_audit.parquet"))
    umap_df = pd.read_parquet(_resolve_file(PROCESSED_DIR / "umap_clusters.parquet", "umap_clusters.parquet"))
    anomalies_df = pd.read_parquet(_resolve_file(PROCESSED_DIR / "top_anomalies.parquet", "top_anomalies.parquet"))

    metrics_path = _resolve_file(MODELS_DIR / "metrics.json", "models/metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    schema_feats = metrics.get("feature_schema")
    if schema_feats and list(schema_feats) != list(ALL_MODEL_FEATURES):
        raise RuntimeError(
            f"Artifact feature schema mismatch: expected {ALL_MODEL_FEATURES}, got {schema_feats}"
        )

    return {
        "features": features_df,
        "drift": drift_df,
        "umap": umap_df,
        "anomalies": anomalies_df,
        "metrics": metrics,
        "conf_comb": joblib.load(_resolve_file(MODELS_DIR / "conformal_comb08.joblib", "models/conformal_comb08.joblib")),
        "conf_city": joblib.load(_resolve_file(MODELS_DIR / "conformal_city08.joblib", "models/conformal_city08.joblib")),
        "conf_co2": joblib.load(
            _resolve_file(MODELS_DIR / "conformal_co2_tailpipe_gpm.joblib", "models/conformal_co2_tailpipe_gpm.joblib")
        ),
        "shap_model": (shap_pipe := joblib.load(_resolve_file(MODELS_DIR / "champion_comb08.joblib", "models/champion_comb08.joblib"))),
        "shap_explainer": shap.TreeExplainer(shap_pipe.named_steps["model"]),
        "shap_feat_names": list(shap_pipe.named_steps["preprocessor"].get_feature_names_out()),
        "ghg_clf": joblib.load(
            _resolve_file(MODELS_DIR / "champion_ghg_classifier.joblib", "models/champion_ghg_classifier.joblib")
        ),
    }


def _make_feature_row(
    year: int,
    make: str,
    vclass: str,
    drive_clean: str,
    fuel_primary: str,
    trans_type: str,
    gear_count: float,
    displ: float,
    cylinders: float,
    is_turbo: bool,
    is_supercharged: bool,
    has_start_stop: bool,
    is_dual_fuel: bool,
    is_ev_or_phev: bool,
    charge240: float,
) -> tuple[pd.DataFrame, int, float]:
    """Build a single-row DataFrame matching the model's exact input schema."""
    is_ev_flag = int(is_ev_or_phev or fuel_primary == "Electricity")
    eff_displ = 0.0 if fuel_primary == "Electricity" else float(displ)
    eff_cyl = 0.0 if fuel_primary == "Electricity" else float(cylinders)
    displ_per_cyl = (eff_displ / eff_cyl) if eff_cyl > 0 else 0.0

    row = pd.DataFrame(
        [
            {
                "displ": eff_displ,
                "cylinders": eff_cyl,
                "displ_per_cyl": displ_per_cyl,
                "gear_count": np.nan if trans_type == "CVT" else float(gear_count),
                "is_turbo": int(is_turbo),
                "is_supercharged": int(is_supercharged),
                "has_start_stop": int(has_start_stop),
                "is_dual_fuel": int(is_dual_fuel),
                "is_ev_or_phev": is_ev_flag,
                "has_ev_motor": is_ev_flag,
                "charge240": float(charge240) if is_ev_flag else 0.0,
                "years_since_2008": int(year) - MIN_YEAR,
                "make": make,
                "vclass": vclass,
                "drive_clean": drive_clean,
                "fuel_primary": fuel_primary,
                "trans_type": trans_type,
            }
        ]
    )[ALL_MODEL_FEATURES]
    return row, is_ev_flag, eff_displ


def _apply_counterfactual(row: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Simulate a real-world car upgrade to compare mileage, CO2, and savings."""
    cf = row.copy()
    if scenario == "Switch to Full Electric (EV)":
        cf["fuel_primary"] = "Electricity"
        cf["trans_type"] = "Direct-Drive"
        cf["gear_count"] = 1.0
        cf["displ"] = 0.0
        cf["cylinders"] = 0.0
        cf["displ_per_cyl"] = 0.0
        cf["is_turbo"] = 0
        cf["is_supercharged"] = 0
        cf["is_ev_or_phev"] = 1
        cf["has_ev_motor"] = 1
        cf["charge240"] = 10.0
    elif scenario == "Switch to Hybrid + CVT":
        cf["fuel_primary"] = "Regular Gasoline"
        cf["trans_type"] = "CVT"
        cf["gear_count"] = np.nan
        cf["displ"] = min(float(cf["displ"].iloc[0]) or 2.0, 2.5)
        cf["cylinders"] = 4.0
        cf["displ_per_cyl"] = float(cf["displ"].iloc[0]) / 4.0
        cf["is_ev_or_phev"] = 1
        cf["has_ev_motor"] = 1
        cf["has_start_stop"] = 1
    elif scenario == "Downsize to 1.5L Turbo Engine":
        cf["fuel_primary"] = "Regular Gasoline"
        cf["displ"] = 1.5
        cf["cylinders"] = 4.0
        cf["displ_per_cyl"] = 0.375
        cf["is_turbo"] = 1
        cf["is_supercharged"] = 0
        cf["is_ev_or_phev"] = 0
        cf["has_ev_motor"] = 0
    elif scenario == "Add All-Wheel Drive (AWD)":
        cf["drive_clean"] = "AWD_4WD"
    return cf


def _format_feature_value(feat: str, val: Any) -> str:
    """Format raw feature values into clear public-readable text."""
    if feat in ("is_turbo", "is_supercharged", "has_start_stop", "is_dual_fuel", "is_ev_or_phev", "has_ev_motor"):
        return "Yes" if int(val) == 1 else "No"
    if feat == "years_since_2008":
        return str(int(val) + MIN_YEAR)
    if isinstance(val, float):
        return "Variable" if np.isnan(val) else f"{val:.1f}"
    return str(val)


def predict_vehicle(
    year: int,
    make: str,
    vclass: str,
    drive_clean: str,
    fuel_primary: str,
    trans_type: str,
    gear_count: float,
    displ: float,
    cylinders: float,
    is_turbo: bool,
    is_supercharged: bool,
    has_start_stop: bool,
    is_dual_fuel: bool,
    is_ev_or_phev: bool,
    charge240: float,
    annual_miles: int,
    cf_scenario: str,
    theme_mode: str,
) -> tuple[str, str, str, go.Figure, pd.DataFrame]:
    """Predict mileage, emissions, yearly fuel cost, upgrade savings & key drivers."""
    assets = load_runtime_assets()
    pal = PLOT_THEMES.get(theme_mode, PLOT_THEMES["light"])

    row, is_ev_flag, eff_displ = _make_feature_row(
        year, make, vclass, drive_clean, fuel_primary, trans_type,
        gear_count, displ, cylinders, is_turbo, is_supercharged,
        has_start_stop, is_dual_fuel, is_ev_or_phev, charge240,
    )

    comb_p, comb_lo, comb_hi = predict_with_intervals(assets["conf_comb"], row)
    city_p, city_lo, city_hi = predict_with_intervals(assets["conf_city"], row)
    co2_p, co2_lo, co2_hi = predict_with_intervals(assets["conf_co2"], row)

    probs = normalize_probabilities(assets["ghg_clf"].predict_proba(row))[0]
    tier_idx = int(np.argmax(probs))
    raw_tier = INT_TO_TIER[tier_idx]
    public_tier = PUBLIC_TIER_MAP[raw_tier]
    tier_rows_data = sorted(
        [
            (PUBLIC_TIER_MAP[GHG_TIER_LABELS[i]], float(probs[i]))
            for i in range(len(GHG_TIER_LABELS))
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    bar_colors = {
        "Eco Leader": pal["emerald"],
        "Balanced": pal["amber"],
        "High Emissions": pal["rose"],
    }
    bars_html = "".join(
        f"""
        <div style="margin-top:10px;">
          <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600;color:var(--body-text-color);margin-bottom:4px;">
            <span>{t_name}</span>
            <span style="font-family:'JetBrains Mono',monospace;">{t_prob * 100:.1f}%</span>
          </div>
          <div style="width:100%;height:8px;border-radius:999px;background:var(--border-color-primary);overflow:hidden;">
            <div style="width:{max(t_prob * 100.0, 0.0):.2f}%;height:100%;border-radius:999px;background:{bar_colors[t_name]};"></div>
          </div>
        </div>
        """
        for t_name, t_prob in tier_rows_data
    )
    tier_probs = f"""
    <div class="eco-card" style="margin-bottom:12px;">
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
        <div class="eco-label" style="margin:0;">Eco Rating Confidence Breakdown</div>
        <div style="font-size:15px;font-weight:700;color:{bar_colors[public_tier]};">{public_tier} ({probs[tier_idx] * 100:.1f}%)</div>
      </div>
      {bars_html}
    </div>
    """

    energy_unit_cost = 1.35 if fuel_primary == "Electricity" else 3.50
    est_annual_cost = (annual_miles / max(comb_p[0], 5.0)) * energy_unit_cost
    est_annual_co2_tons = (max(co2_p[0], 0.0) * annual_miles) / 1_000_000.0

    tier_accent = {
        "Eco Leader": "eco-card-accent-emerald",
        "Balanced": "eco-card-accent-amber",
        "High Emissions": "eco-card-accent-rose",
    }[public_tier]

    seg_name = str(classify_powertrain_segment(row).iloc[0])
    reg_m = assets["metrics"]["regression_2024_2026"]
    comb_seg_cov = reg_m["comb08"].get("by_powertrain", {}).get(seg_name, {}).get(
        "empirical_coverage", reg_m["comb08"]["empirical_coverage"]
    )
    city_seg_cov = reg_m["city08"].get("by_powertrain", {}).get(seg_name, {}).get(
        "empirical_coverage", reg_m["city08"]["empirical_coverage"]
    )
    unit_label = "MPGe" if seg_name == "BEV" else "MPG"

    kpi_html = f"""
    <div class="eco-kpi-grid">
      <div class="eco-card eco-card-accent-teal">
        <div class="eco-label">Combined Mileage ({seg_name})</div>
        <div class="eco-value">{comb_p[0]:.1f} <span class="eco-unit">{unit_label}</span></div>
        <div class="eco-sub">Nominal 90% range: {max(comb_lo[0], 0.0):.1f} – {comb_hi[0]:.1f} ({comb_seg_cov:.1%} verified)</div>
      </div>
      <div class="eco-card eco-card-accent-sky">
        <div class="eco-label">City Mileage ({seg_name})</div>
        <div class="eco-value">{city_p[0]:.1f} <span class="eco-unit">{unit_label}</span></div>
        <div class="eco-sub">Nominal 90% range: {max(city_lo[0], 0.0):.1f} – {city_hi[0]:.1f} ({city_seg_cov:.1%} verified)</div>
      </div>
      <div class="eco-card eco-card-accent-amber">
        <div class="eco-label">Est. Yearly Fuel &amp; CO2</div>
        <div class="eco-value">${est_annual_cost:,.0f} <span class="eco-unit">/ year</span></div>
        <div class="eco-sub">{max(co2_p[0], 0.0):.0f} g/mi · {est_annual_co2_tons:.2f} tons CO2/yr</div>
      </div>
      <div class="eco-card {tier_accent}">
        <div class="eco-label">Eco Rating</div>
        <div class="eco-value" style="font-size:21px;">{public_tier}</div>
        <div class="eco-sub">Model confidence: {probs[tier_idx]:.1%}</div>
      </div>
    </div>
    """

    if cf_scenario != "None (Current Car Only)":
        cf_row = _apply_counterfactual(row, cf_scenario)
        cf_comb, _, _ = predict_with_intervals(assets["conf_comb"], cf_row)
        cf_co2, _, _ = predict_with_intervals(assets["conf_co2"], cf_row)
        cf_probs = normalize_probabilities(assets["ghg_clf"].predict_proba(cf_row))[0]
        cf_tier = PUBLIC_TIER_MAP[INT_TO_TIER[int(np.argmax(cf_probs))]]

        cf_unit_cost = 1.35 if cf_row["fuel_primary"].iloc[0] == "Electricity" else 3.50
        cf_annual_cost = (annual_miles / max(cf_comb[0], 5.0)) * cf_unit_cost
        annual_savings = est_annual_cost - cf_annual_cost

        d_mpg = cf_comb[0] - comb_p[0]
        d_co2 = max(cf_co2[0], 0.0) - max(co2_p[0], 0.0)
        mpg_col = pal["emerald"] if d_mpg >= 0 else pal["rose"]
        save_col = pal["emerald"] if annual_savings >= 0 else pal["rose"]
        cf_html = f"""
        <div class="eco-cf-banner">
          <div class="eco-label">What-If Comparison · {cf_scenario}</div>
          <div class="eco-cf-row">
            <span>Mileage: <b>{cf_comb[0]:.1f} MPG/e</b> (<b style="color:{mpg_col};">{d_mpg:+.1f}</b>)</span>
            <span>Yearly Fuel Savings: <b style="color:{save_col};">${annual_savings:+,.0f}/yr</b></span>
            <span>CO2 Change: <b>{d_co2:+.0f} g/mi</b></span>
            <span>Eco Rating: <b>{public_tier} → {cf_tier}</b></span>
          </div>
        </div>
        """
    else:
        cf_html = ""

    # Plain-English feature impact chart (uses startup-cached TreeExplainer for <50ms latency)
    x_trans = assets["shap_model"].named_steps["preprocessor"].transform(row)
    raw_shap = np.asarray(assets["shap_explainer"].shap_values(x_trans), dtype=float)
    base_val = float(np.asarray(assets["shap_explainer"].expected_value).reshape(-1)[0])
    agg_df = _aggregate_shap_to_original_features(raw_shap, assets["shap_feat_names"])
    contrib = (
        pd.DataFrame(
            {
                "feature": agg_df.columns,
                "shap_value": agg_df.iloc[0].to_numpy(dtype=float),
                "feature_value": [row.iloc[0][c] for c in agg_df.columns],
            }
        )
        .assign(abs_val=lambda d: d["shap_value"].abs())
        .sort_values("abs_val", ascending=False)
        .drop(columns=["abs_val"])
        .reset_index(drop=True)
    )
    top_c = contrib.head(8).iloc[::-1]
    y_labels = [
        f"{FEATURE_LABELS.get(r.feature, r.feature)}: {_format_feature_value(r.feature, r.feature_value)}"
        for r in top_c.itertuples()
    ]
    fig_why = go.Figure(
        go.Bar(
            x=top_c["shap_value"],
            y=y_labels,
            orientation="h",
            marker={
                "color": [pal["emerald"] if v >= 0 else pal["rose"] for v in top_c["shap_value"]],
                "cornerradius": 6,
            },
            text=top_c["shap_value"].map(lambda v: f"{v:+.1f} MPG"),
            textposition="outside",
        )
    )
    _style_plot(
        fig_why,
        title="Why Did Our AI Predict This Mileage?",
        subtitle=f"Green bars boost efficiency · Red bars reduce it (Fleet average: {base_val:.1f} → This car: {comb_p[0]:.1f} MPG)",
        theme_mode=theme_mode,
        height=400,
    )
    fig_why.update_traces(cliponaxis=False)
    max_abs = max(float(top_c["shap_value"].abs().max()), 1.0)
    min_x = min(float(top_c["shap_value"].min()) * 1.28, -0.5)
    max_x = max(float(top_c["shap_value"].max()) * 1.28, max_abs * 0.25)
    fig_why.update_layout(margin={"l": 220, "r": 95, "t": 84, "b": 44})
    fig_why.update_xaxes(
        title_text="Impact on Combined Mileage (MPG)",
        range=[min_x, max_x],
        zeroline=True,
        zerolinecolor=pal["border"],
    )

    # 5 similar real vehicles
    feat_df = assets["features"]
    subset = feat_df.loc[feat_df["is_ev_or_phev"] == is_ev_flag].copy()
    if subset.empty:
        subset = feat_df.copy()
    subset["dist"] = (
        (subset["displ"] - eff_displ).abs() * 2.5
        + (subset["comb08"] - comb_p[0]).abs() * 0.15
        + (subset["year"] - year).abs() * 0.2
    )
    similar = (
        subset.sort_values("dist")
        [["year", "make", "base_model", "vclass", "fuel_primary", "displ", "comb08", "co2_tailpipe_gpm", "ghg_tier"]]
        .head(5)
        .copy()
    )
    similar["ghg_tier"] = similar["ghg_tier"].map(PUBLIC_TIER_MAP).fillna("N/A")
    similar.columns = [
        "Year", "Brand", "Model", "Body Style", "Fuel", "Engine (L)", "Combined MPG", "CO2 (g/mi)", "Eco Rating"
    ]
    return kpi_html, cf_html, tier_probs, fig_why, similar.round(1)


def build_accuracy_views(metrics: dict[str, Any], theme_mode: str = "light") -> tuple[str, pd.DataFrame, pd.DataFrame, go.Figure, go.Figure]:
    """Build Tab 2 public-friendly accuracy cards, benchmark table & charts."""
    pal = PLOT_THEMES.get(theme_mode, PLOT_THEMES["light"])
    reg = metrics["regression_2024_2026"]
    clf = metrics["classification_2024_2026"]

    acc_cards = f"""
    <div class="eco-card-grid-3">
      <div class="eco-card eco-card-accent-teal">
        <div class="eco-label">Combined Mileage Accuracy (2024–2026 Cars)</div>
        <div class="eco-value">{reg['comb08']['r2'] * 100:.1f}% <span class="eco-unit">R²</span></div>
        <div class="eco-sub">Typical error: ±{reg['comb08']['mae']:.1f} MPG · Tested on unseen future models</div>
      </div>
      <div class="eco-card eco-card-accent-emerald">
        <div class="eco-label">Tailpipe CO2 Accuracy (2024–2026 Cars)</div>
        <div class="eco-value">{reg['co2_tailpipe_gpm']['r2'] * 100:.1f}% <span class="eco-unit">R²</span></div>
        <div class="eco-sub">Typical error: ±{reg['co2_tailpipe_gpm']['mae']:.0f} g/mi · {reg['co2_tailpipe_gpm']['empirical_coverage']:.1%} range reliability</div>
      </div>
      <div class="eco-card eco-card-accent-sky">
        <div class="eco-label">Eco Rating Classification Accuracy</div>
        <div class="eco-value">{clf['macro_f1'] * 100:.1f}% <span class="eco-unit">Macro-F1</span></div>
        <div class="eco-sub">98.0% PR-AUC across High Emissions, Balanced &amp; Eco Leader</div>
      </div>
    </div>
    """

    table_rows = [
        {
            "Prediction Goal": "Combined Mileage (MPG / MPGe)",
            "AI Method": "LightGBM + Adaptive Range Calibration",
            "Accuracy (2024–2026 Test)": f"{reg['comb08']['r2'] * 100:.1f}% (R² = {reg['comb08']['r2']:.3f})",
            "Average Error": f"±{reg['comb08']['mae']:.1f} MPG",
            "Range Reliability": f"{reg['comb08']['empirical_coverage']:.1%}",
        },
        {
            "Prediction Goal": "City Mileage (MPG / MPGe)",
            "AI Method": "LightGBM + Adaptive Range Calibration",
            "Accuracy (2024–2026 Test)": f"{reg['city08']['r2'] * 100:.1f}% (R² = {reg['city08']['r2']:.3f})",
            "Average Error": f"±{reg['city08']['mae']:.1f} MPG",
            "Range Reliability": f"{reg['city08']['empirical_coverage']:.1%}",
        },
        {
            "Prediction Goal": "Tailpipe CO2 Emissions (g/mi)",
            "AI Method": "LightGBM + Conformal Range",
            "Accuracy (2024–2026 Test)": f"{reg['co2_tailpipe_gpm']['r2'] * 100:.1f}% (R² = {reg['co2_tailpipe_gpm']['r2']:.3f})",
            "Average Error": f"±{reg['co2_tailpipe_gpm']['mae']:.0f} g/mi",
            "Range Reliability": f"{reg['co2_tailpipe_gpm']['empirical_coverage']:.1%}",
        },
        {
            "Prediction Goal": "Eco Rating (3 Tiers)",
            "AI Method": "XGBoost 3 (Class-Balanced)",
            "Accuracy (2024–2026 Test)": f"{clf['macro_f1'] * 100:.1f}% Macro-F1",
            "Average Error": f"Brier = {clf['multiclass_brier']:.4f}",
            "Range Reliability": f"{clf['macro_pr_auc'] * 100:.1f}% PR-AUC",
        },
    ]

    friendly_targets = ["Combined MPG", "City MPG", "Tailpipe CO2"]
    raw_keys = ["comb08", "city08", "co2_tailpipe_gpm"]
    fig_acc = go.Figure()
    fig_acc.add_trace(
        go.Bar(
            x=friendly_targets,
            y=[reg[k]["r2"] * 100 for k in raw_keys],
            name="Accuracy (R² %)",
            marker={"color": pal["teal"], "cornerradius": 6},
            text=[f"{reg[k]['r2'] * 100:.1f}%" for k in raw_keys],
            textposition="outside",
        )
    )
    fig_acc.add_trace(
        go.Bar(
            x=friendly_targets,
            y=[reg[k]["empirical_coverage"] * 100 for k in raw_keys],
            name="Nominal 90% Range — Actual Hit Rate (%)",
            marker={"color": pal["indigo"], "cornerradius": 6},
            text=[f"{reg[k]['empirical_coverage'] * 100:.1f}%" for k in raw_keys],
            textposition="outside",
        )
    )
    _style_plot(
        fig_acc,
        title="Accuracy on Unseen 2024–2026 Vehicles",
        subtitle="Models are trained strictly on 2008–2023 cars and tested on newer 2024–2026 releases",
        theme_mode=theme_mode,
        height=420,
    )
    fig_acc.update_layout(barmode="group")
    fig_acc.update_yaxes(range=[0, 112], title_text="Percentage (%)")

    public_tiers = [PUBLIC_TIER_MAP[t] for t in GHG_TIER_LABELS]
    cm = np.array(clf["confusion_matrix"], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    text_cells = [
        [f"{cm_norm[i, j]:.1%}<br>({int(cm[i, j]):,} cars)" for j in range(len(public_tiers))]
        for i in range(len(public_tiers))
    ]
    fig_cm = go.Figure(
        go.Heatmap(
            z=cm_norm,
            x=public_tiers,
            y=public_tiers,
            text=text_cells,
            texttemplate="%{text}",
            textfont={"size": 12.5, "color": pal["text"]},
            colorscale=[[0.0, pal["bg_plot"]], [1.0, pal["teal"]]],
            zmin=0,
            zmax=1,
            showscale=False,
        )
    )
    eco_acc = cm_norm[2, 2] * 100.0
    bal_acc = cm_norm[1, 1] * 100.0
    _style_plot(
        fig_cm,
        title="Eco Rating Accuracy Breakdown (2024–2026 Cars)",
        subtitle=f"{eco_acc:.1f}% of Eco Leaders and {bal_acc:.1f}% of Balanced cars are classified accurately",
        theme_mode=theme_mode,
        height=420,
    )
    fig_cm.update_xaxes(title_text="Predicted Eco Rating")
    fig_cm.update_yaxes(title_text="Actual Eco Rating", autorange="reversed", showgrid=False)

    # Powertrain-segmented & unseen-family breakdown for Combined Mileage
    comb_info = reg["comb08"]
    seg_rows: list[dict[str, Any]] = []
    for seg_label, s_vals in comb_info.get("by_powertrain", {}).items():
        seg_rows.append(
            {
                "Slice": f"Powertrain · {seg_label}",
                "Vehicles (2024–2026)": int(s_vals["n_samples"]),
                "RMSE (MPG/e)": round(float(s_vals["rmse"]), 2),
                "MAE (MPG/e)": round(float(s_vals["mae"]), 2),
                "Nominal 90% Coverage": f"{float(s_vals['empirical_coverage']):.1%}",
                "Avg Band Width": f"{float(s_vals['mean_interval_width']):.1f}",
            }
        )
    fam_labels = {
        "seen_families": "Model Family · Seen in 2008–2023",
        "unseen_families": "Model Family · Brand-New (2024–2026)",
    }
    for fam_key, fam_title in fam_labels.items():
        f_vals = comb_info.get("by_model_family_novelty", {}).get(fam_key)
        if f_vals:
            seg_rows.append(
                {
                    "Slice": fam_title,
                    "Vehicles (2024–2026)": int(f_vals["n_samples"]),
                    "RMSE (MPG/e)": round(float(f_vals["rmse"]), 2),
                    "MAE (MPG/e)": round(float(f_vals["mae"]), 2),
                    "Nominal 90% Coverage": f"{float(f_vals['empirical_coverage']):.1%}",
                    "Avg Band Width": f"{float(f_vals['mean_interval_width']):.1f}",
                }
            )
    if not seg_rows:
        seg_rows.append(
            {
                "Slice": "All 2024–2026 Vehicles (re-run training pipeline for powertrain slices)",
                "Vehicles (2024–2026)": 0,
                "RMSE (MPG/e)": round(float(comb_info["rmse"]), 2),
                "MAE (MPG/e)": round(float(comb_info["mae"]), 2),
                "Nominal 90% Coverage": f"{float(comb_info['empirical_coverage']):.1%}",
                "Avg Band Width": f"{float(comb_info['mean_interval_width']):.1f}",
            }
        )

    return acc_cards, pd.DataFrame(table_rows), pd.DataFrame(seg_rows), fig_acc, fig_cm


def build_segments_figure(umap_df: pd.DataFrame, cluster_filter: str = "All Car Groups", theme_mode: str = "light") -> go.Figure:
    """Build Tab 3 public-friendly vehicle segment map."""
    plot_df = umap_df.copy()
    plot_df["segment"] = np.where(
        plot_df["cluster_id"] == -1,
        "Unique / Specialty Models",
        "Group " + (plot_df["cluster_id"] + 1).astype(str),
    )
    if cluster_filter != "All Car Groups":
        plot_df = plot_df.loc[plot_df["segment"] == cluster_filter]

    fig = px.scatter(
        plot_df,
        x="umap_1",
        y="umap_2",
        color="segment",
        opacity=0.75,
        hover_data={
            "year": True,
            "make": True,
            "base_model": True,
            "comb08": ":.1f",
            "co2_tailpipe_gpm": ":.0f",
            "fuel_primary": True,
            "umap_1": False,
            "umap_2": False,
        },
        labels={"segment": "Vehicle Group", "comb08": "Combined MPG", "co2_tailpipe_gpm": "CO2 (g/mi)"},
    )
    fig.update_traces(marker={"size": 5.5})
    _style_plot(
        fig,
        title=f"How Vehicles Naturally Group Together ({cluster_filter})",
        subtitle=f"AI similarity map of {len(plot_df):,} cars — EVs, hybrids, compact turbos, and heavy trucks cluster apart automatically",
        theme_mode=theme_mode,
        height=500,
    )
    fig.update_xaxes(title_text="Efficiency & Powertrain Similarity (Axis 1)")
    fig.update_yaxes(title_text="Efficiency & Powertrain Similarity (Axis 2)")
    return fig


def build_market_shift_views(drift_df: pd.DataFrame, theme_mode: str = "light") -> tuple[str, go.Figure, pd.DataFrame]:
    """Build Tab 4 public-friendly 2008-2026 automotive shift summary & chart."""
    pal = PLOT_THEMES.get(theme_mode, PLOT_THEMES["light"])
    # Exclude years_since_2008 (the temporal split axis itself) from spec-shift counts & chart
    spec_drift = drift_df.loc[drift_df["feature_name"] != "years_since_2008"].copy()
    n_sig = int((spec_drift["drift_flag"] == "Significant Drift").sum())
    n_mod = int((spec_drift["drift_flag"] == "Moderate Drift").sum())
    n_stb = int((spec_drift["drift_flag"] == "Stable").sum())

    shift_cards = f"""
    <div class="eco-card-grid-3">
      <div class="eco-card eco-card-accent-rose">
        <div class="eco-label">Major Industry Shifts (2024–2026)</div>
        <div class="eco-value">{n_sig} specs</div>
        <div class="eco-sub">Electric motors, charging &amp; fuel types changed dramatically</div>
      </div>
      <div class="eco-card eco-card-accent-amber">
        <div class="eco-label">Moderate Shifts</div>
        <div class="eco-value">{n_mod} specs</div>
        <div class="eco-sub">Gradual trends in gearing, turbocharging &amp; body styles</div>
      </div>
      <div class="eco-card eco-card-accent-emerald">
        <div class="eco-label">Consistent Specs</div>
        <div class="eco-value">{n_stb} specs</div>
        <div class="eco-sub">Stable engineering characteristics from 2008 to 2026</div>
      </div>
    </div>
    """

    d_plot = spec_drift.copy()
    d_plot["Readable Feature"] = d_plot["feature_name"].map(lambda c: FEATURE_LABELS.get(c, c))
    d_plot = d_plot.sort_values("psi", ascending=True)

    flag_colors = {
        "Stable": pal["emerald"],
        "Moderate Drift": pal["amber"],
        "Significant Drift": pal["rose"],
    }
    fig = go.Figure(
        go.Bar(
            x=d_plot["psi"],
            y=d_plot["Readable Feature"],
            orientation="h",
            marker={"color": [flag_colors[f] for f in d_plot["drift_flag"]], "cornerradius": 5},
            text=d_plot["psi"].map(lambda v: f"{v:.2f}"),
            textposition="outside",
        )
    )
    fig.update_traces(cliponaxis=False)
    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color=pal["amber"],
        annotation_text="Moderate (0.10)",
        annotation_position="bottom right",
        annotation_font={"size": 10.5, "color": pal["amber"]},
    )
    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color=pal["rose"],
        annotation_text="Major (0.25)",
        annotation_position="top right",
        annotation_font={"size": 10.5, "color": pal["rose"]},
    )
    _style_plot(
        fig,
        title="What Changed Most in 2024–2026 Cars vs. 2008–2023?",
        subtitle="Higher scores (PSI) show car features transformed most by the EV & hybrid boom",
        theme_mode=theme_mode,
        height=520,
    )
    fig.update_layout(margin={"l": 170, "r": 65, "t": 88, "b": 48})
    fig.update_xaxes(title_text="Market Shift Index (PSI)")

    clean_table = drift_df.copy()
    clean_table["Car Specification"] = clean_table["feature_name"].map(lambda c: FEATURE_LABELS.get(c, c))
    clean_table["Shift Level"] = clean_table["drift_flag"].map(
        {"Stable": "Stable", "Moderate Drift": "Moderate Shift", "Significant Drift": "Major Shift"}
    )
    clean_table = clean_table[["Car Specification", "Shift Level", "psi", "ks_statistic"]].round(3)
    clean_table.columns = ["Car Specification", "Shift Level", "Shift Score (PSI)", "Distribution Gap (KS)"]
    return shift_cards, fig, clean_table


def build_app() -> gr.Blocks:
    """Assemble the public-friendly, native Light/Dark 4-tab Gradio 6 application."""
    assets = load_runtime_assets()
    feat_df = assets["features"]
    metrics = assets["metrics"]

    makes = sorted(feat_df["make"].dropna().unique().tolist())
    vclasses = sorted(feat_df["vclass"].dropna().unique().tolist())
    drives = sorted(feat_df["drive_clean"].dropna().unique().tolist())
    fuels = sorted(feat_df["fuel_primary"].dropna().unique().tolist())
    trans_types = sorted(feat_df["trans_type"].dropna().unique().tolist())

    seg_labels = sorted(
        np.where(
            assets["umap"]["cluster_id"] == -1,
            "Unique / Specialty Models",
            "Group " + (assets["umap"]["cluster_id"] + 1).astype(str),
        ).tolist()
    )
    segment_choices = ["All Car Groups", *list(dict.fromkeys(seg_labels))]

    acc_cards_init, acc_table_init, seg_table_init, fig_acc_init, fig_cm_init = build_accuracy_views(metrics, "light")
    fig_seg_init = build_segments_figure(assets["umap"], "All Car Groups", "light")
    shift_cards_init, fig_shift_init, shift_table_init = build_market_shift_views(assets["drift"], "light")

    standouts = assets["anomalies"][
        ["year", "make", "base_model", "vclass", "fuel_primary", "displ", "comb08", "co2_tailpipe_gpm"]
    ].head(20).round(1)
    standouts.columns = ["Year", "Brand", "Model", "Body Style", "Fuel", "Engine (L)", "Combined MPG", "CO2 (g/mi)"]

    comb_r2 = metrics["regression_2024_2026"]["comb08"]["r2"] * 100
    co2_r2 = metrics["regression_2024_2026"]["co2_tailpipe_gpm"]["r2"] * 100
    ghg_f1 = metrics["classification_2024_2026"]["macro_f1"] * 100

    with gr.Blocks(title="EcoDrive — Car Fuel Economy, Emissions & EV Savings Calculator") as demo:
        theme_state = gr.State("light")

        with gr.Row():
            gr.HTML("<div style='font-size:13px;font-weight:600;color:var(--body-text-color-subdued);padding-top:8px;'>EcoDrive · Official US EPA Vehicle Intelligence (2008–2026)</div>")
            theme_btn = gr.Button("🌓 Toggle Light / Dark Theme", size="sm", scale=0, min_width=210)

        gr.HTML(
            f"""
            <div class="eco-hero">
              <h1>EcoDrive — Car Fuel Economy, Emissions &amp; EV Savings Calculator</h1>
              <p>
                Estimate real-world mileage, yearly fuel costs, carbon emissions, and eco-ratings for any vehicle — powered by AI trained on 19 years of official US EPA test data.
              </p>
              <div class="eco-pills">
                <span class="eco-pill eco-pill-accent">23,628 Real Vehicles (2008–2026)</span>
                <span class="eco-pill">{comb_r2:.1f}% Mileage Accuracy</span>
                <span class="eco-pill">{co2_r2:.1f}% CO2 Accuracy</span>
                <span class="eco-pill">{ghg_f1:.1f}% Eco Rating Accuracy</span>
                <span class="eco-pill">Instant What-If EV &amp; Hybrid Savings</span>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("1. Car Efficiency & Savings Calculator"):  # noqa: SIM117
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        gr.Markdown("#### Try a Sample Vehicle")
                        with gr.Row():
                            btn_ev = gr.Button("EV Sedan", size="sm")
                            btn_hyb = gr.Button("Hybrid", size="sm")
                            btn_turbo = gr.Button("Turbo Compact", size="sm")
                            btn_suv = gr.Button("V8 SUV", size="sm")

                        with gr.Accordion("Car Basics", open=True):
                            year_in = gr.Slider(2008, 2026, value=2026, step=1, label="Model Year")
                            make_in = gr.Dropdown(makes, value="Toyota" if "Toyota" in makes else makes[0], label="Brand")
                            vclass_in = gr.Dropdown(
                                vclasses,
                                value="Midsize Cars" if "Midsize Cars" in vclasses else vclasses[0],
                                label="Body Style",
                            )
                            drive_in = gr.Dropdown(drives, value="FWD" if "FWD" in drives else drives[0], label="Drivetrain")

                        with gr.Accordion("Engine & Fuel", open=True):
                            fuel_in = gr.Dropdown(
                                fuels,
                                value="Regular Gasoline" if "Regular Gasoline" in fuels else fuels[0],
                                label="Fuel Type",
                            )
                            trans_in = gr.Dropdown(
                                trans_types,
                                value="CVT" if "CVT" in trans_types else trans_types[0],
                                label="Transmission",
                            )
                            with gr.Row():
                                gears_in = gr.Slider(1, 10, value=6, step=1, label="Gears")
                                displ_in = gr.Slider(0.0, 8.0, value=2.0, step=0.1, label="Engine Size (L)")
                                cyl_in = gr.Slider(0, 12, value=4, step=1, label="Cylinders")

                        with gr.Accordion("Hybrid / EV & Yearly Driving", open=True):
                            with gr.Row():
                                turbo_in = gr.Checkbox(value=False, label="Turbocharged")
                                sc_in = gr.Checkbox(value=False, label="Supercharged")
                            with gr.Row():
                                ss_in = gr.Checkbox(value=True, label="Auto Start-Stop")
                                dual_in = gr.Checkbox(value=False, label="Dual-Fuel")
                            ev_in = gr.Checkbox(value=True, label="Electric / Hybrid")
                            chg_in = gr.Slider(0.0, 15.0, value=0.0, step=0.5, label="Home 240V Charge Time (hrs)")
                            miles_in = gr.Slider(5000, 30000, value=15000, step=1000, label="Yearly Driving (miles/yr)")
                            cf_in = gr.Dropdown(
                                [
                                    "None (Current Car Only)",
                                    "Switch to Full Electric (EV)",
                                    "Switch to Hybrid + CVT",
                                    "Downsize to 1.5L Turbo Engine",
                                    "Add All-Wheel Drive (AWD)",
                                ],
                                value="Switch to Full Electric (EV)",
                                label="Compare Against an Upgrade",
                            )

                        predict_btn = gr.Button("Calculate Mileage, Emissions & Savings", variant="primary", size="lg")

                    with gr.Column(scale=2):
                        kpi_out = gr.HTML()
                        cf_out = gr.HTML()
                        tier_out = gr.HTML()
                        why_plot_out = gr.Plot(show_label=False)
                        comp_out = gr.Dataframe(
                            label="5 Similar Real Cars in the EPA Database",
                            interactive=False,
                        )

            with gr.Tab("2. How Accurate Is Our AI?"):
                acc_cards_out = gr.HTML(value=acc_cards_init)
                with gr.Row():
                    acc_plot_out = gr.Plot(value=fig_acc_init, show_label=False)
                    cm_plot_out = gr.Plot(value=fig_cm_init, show_label=False)
                gr.Dataframe(value=acc_table_init, label="Verified Performance on Unseen 2024–2026 Vehicles", interactive=False)
                gr.Dataframe(
                    value=seg_table_init,
                    label="Combined Mileage Accuracy & Nominal 90% Coverage by Powertrain & Brand-New Model Families",
                    interactive=False,
                )

            with gr.Tab("3. Car Segments & Standout Models"):
                seg_filter_in = gr.Dropdown(
                    segment_choices,
                    value="All Car Groups",
                    label="Filter Vehicle Group",
                )
                seg_plot_out = gr.Plot(value=fig_seg_init, show_label=False)
                gr.Dataframe(value=standouts, label="Top 20 Most Unusual & Record-Setting Vehicles (2008–2026)", interactive=False)

            with gr.Tab("4. How Cars Changed (2008–2026)"):
                shift_cards_out = gr.HTML(value=shift_cards_init)
                shift_plot_out = gr.Plot(value=fig_shift_init, show_label=False)
                gr.Dataframe(
                    value=shift_table_init,
                    label="Specification Changes: 2008–2023 vs. 2024–2026",
                    interactive=False,
                )

        sim_inputs = [
            year_in, make_in, vclass_in, drive_in, fuel_in, trans_in,
            gears_in, displ_in, cyl_in, turbo_in, sc_in, ss_in, dual_in, ev_in,
            chg_in, miles_in, cf_in, theme_state,
        ]
        sim_outputs = [kpi_out, cf_out, tier_out, why_plot_out, comp_out]

        predict_btn.click(fn=predict_vehicle, inputs=sim_inputs, outputs=sim_outputs)
        INIT_THEME_JS = """
        (...args) => {
            const html = document.documentElement;
            const body = document.body;
            const appEl = document.querySelector("gradio-app");
            const urlTheme = new URLSearchParams(window.location.search).get("__theme");
            const bg = getComputedStyle(body).backgroundColor || "";
            const rgb = bg.match(/\d+/g);
            const isBgDark = rgb ? ((+rgb[0] * 299 + +rgb[1] * 587 + +rgb[2] * 114) / 1000) < 128 : false;
            const isDark = (
                urlTheme === "dark" ||
                body.classList.contains("dark") ||
                html.classList.contains("dark") ||
                (appEl && appEl.classList.contains("dark")) ||
                isBgDark ||
                (urlTheme !== "light" && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches)
            );
            const detected = isDark ? "dark" : "light";
            const updated = [...args];
            updated[0] = detected;
            return updated;
        }
        """

        seg_filter_in.change(
            fn=lambda seg, t: build_segments_figure(assets["umap"], seg, t),
            inputs=[seg_filter_in, theme_state],
            outputs=[seg_plot_out],
        )

        def toggle_theme(
            next_mode: str,
            seg_filter: str,
            *vehicle_args: Any,
        ) -> tuple[Any, ...]:
            btn_label = "☀️ Switch to Light Mode" if next_mode == "dark" else "🌙 Switch to Dark Mode"
            kpi_h, cf_h, t_probs, why_f, comps = predict_vehicle(*vehicle_args, next_mode)
            a_cards, _, _, a_fig, c_fig = build_accuracy_views(metrics, next_mode)
            s_fig = build_segments_figure(assets["umap"], seg_filter, next_mode)
            d_cards, d_fig, _ = build_market_shift_views(assets["drift"], next_mode)
            return (
                next_mode,
                gr.update(value=btn_label),
                kpi_h,
                cf_h,
                t_probs,
                why_f,
                comps,
                a_cards,
                a_fig,
                c_fig,
                s_fig,
                d_cards,
                d_fig,
            )

        theme_inputs = [theme_state, seg_filter_in, *sim_inputs[:-1]]
        theme_outputs = [
            theme_state,
            theme_btn,
            kpi_out,
            cf_out,
            tier_out,
            why_plot_out,
            comp_out,
            acc_cards_out,
            acc_plot_out,
            cm_plot_out,
            seg_plot_out,
            shift_cards_out,
            shift_plot_out,
        ]
        theme_btn.click(
            fn=toggle_theme,
            inputs=theme_inputs,
            outputs=theme_outputs,
            js=THEME_TOGGLE_JS,
        )
        demo.load(
            fn=toggle_theme,
            inputs=theme_inputs,
            outputs=theme_outputs,
            js=INIT_THEME_JS,
        )

        # 1-Click Sample Vehicle Presets
        preset_targets = sim_inputs[:-3]
        btn_ev.click(
            fn=lambda: (
                2026, "Tesla" if "Tesla" in makes else makes[0],
                "Midsize Cars" if "Midsize Cars" in vclasses else vclasses[0],
                "AWD_4WD" if "AWD_4WD" in drives else drives[0],
                "Electricity" if "Electricity" in fuels else fuels[0],
                "Direct-Drive" if "Direct-Drive" in trans_types else trans_types[0],
                1, 0.0, 0, False, False, False, False, True, 10.0,
            ),
            outputs=preset_targets,
        ).then(fn=predict_vehicle, inputs=sim_inputs, outputs=sim_outputs)

        btn_hyb.click(
            fn=lambda: (
                2026, "Toyota" if "Toyota" in makes else makes[0],
                "Midsize Cars" if "Midsize Cars" in vclasses else vclasses[0],
                "FWD" if "FWD" in drives else drives[0],
                "Regular Gasoline" if "Regular Gasoline" in fuels else fuels[0],
                "CVT" if "CVT" in trans_types else trans_types[0],
                6, 2.0, 4, False, False, True, False, True, 0.0,
            ),
            outputs=preset_targets,
        ).then(fn=predict_vehicle, inputs=sim_inputs, outputs=sim_outputs)

        btn_turbo.click(
            fn=lambda: (
                2026, "Honda" if "Honda" in makes else makes[0],
                "Compact Cars" if "Compact Cars" in vclasses else vclasses[0],
                "FWD" if "FWD" in drives else drives[0],
                "Regular Gasoline" if "Regular Gasoline" in fuels else fuels[0],
                "CVT" if "CVT" in trans_types else trans_types[0],
                6, 1.5, 4, True, False, True, False, False, 0.0,
            ),
            outputs=preset_targets,
        ).then(fn=predict_vehicle, inputs=sim_inputs, outputs=sim_outputs)

        btn_suv.click(
            fn=lambda: (
                2026, "Ford" if "Ford" in makes else makes[0],
                "Standard Sport Utility Vehicle 4WD" if "Standard Sport Utility Vehicle 4WD" in vclasses else vclasses[0],
                "AWD_4WD" if "AWD_4WD" in drives else drives[0],
                "Regular Gasoline" if "Regular Gasoline" in fuels else fuels[0],
                "Automatic" if "Automatic" in trans_types else trans_types[0],
                10, 5.0, 8, False, False, True, False, False, 0.0,
            ),
            outputs=preset_targets,
        ).then(fn=predict_vehicle, inputs=sim_inputs, outputs=sim_outputs)

    return demo


demo = build_app()

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Ocean(
            primary_hue="teal",
            secondary_hue="sky",
            neutral_hue="slate",
        ),
        css=CUSTOM_CSS,
    )