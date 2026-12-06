# EcoDrive-ML: Advanced Predictive Modeling, Conformal Uncertainty & MLOps on EPA Vehicle Data (2008–2026)

[CI — Lint \& ML Contract Tests](https://www.google.com/search?q=https://github.com/Riddhis2226/eco-drive-ml/actions/workflows/ci.yml)
[Hugging Face Space](https://www.google.com/search?q=https://huggingface.co/spaces/RS2226/eco-drive-ml)
[](https://huggingface.co/datasets/RS2226/eco_drive_ml-metadata)
[](https://www.python.org/)
[](https://github.com/astral-sh/ruff)

**EcoDrive-ML** is an end-to-end **Data Science, Advanced Predictive Modeling, and MLOps** platform analyzing **23,628 official US EPA vehicles (2008–2026)**. Built with a strict three-layer engineering architecture—**Jupyter Notebooks** for research and explainability, **modular Python pipelines** for automation, and **GitHub Actions CI/CT/CD** for testing, retraining, and live **Hugging Face Spaces (Gradio 6)** deployment.

---

## System Architecture

```mermaid
flowchart LR
    EPA["US EPA vehicles.csv.zip (2008-2026)"] --> Ingest["pipelines/run_data_pipeline.py"]
    Ingest --> PG["Local PostgreSQL 18.6 (ecodrive_ml)"]
    PG --> NB["4 Research Notebooks (EDA, Optuna, Calibration, SHAP/Drift)"]
    PG --> Train["pipelines/run_training_pipeline.py (Quality Gates)"]
    Train --> Sync["pipelines/sync_to_hf.py (Atomic Commit + Retry)"]
    Sync --> HFData["Hugging Face Dataset (RS2226/eco_drive_ml-metadata)"]
    HFData --> Space["Live Gradio 6 App (RS2226/eco-drive-ml)"]
    GH["GitHub Actions (ci.yml · ml_pipeline.yml · deploy_hf_space.yml)"] --> Space
```

## v1 → v2 Engineering Audit (Why This Project Exists)

| v1 Capstone Issue | v2 Production Fix in EcoDrive-ML |
| :--- | :--- |
| **Target leakage (`R² = 0.997`)** from feeding derived `Cmb MPG` & `Hwy MPG` into `City MPG` | Enforced `FORBIDDEN_LEAKAGE_COLUMNS` contract tested in `pytest`; models train strictly on 17 physical/powertrain specs |
| **43% of dataset dropped** (2008–2012 wiped out by `dropna` on `Comb CO2`) | Upgraded to consolidated official EPA `vehicles.csv.zip` (**23,628 vehicles, 2008–2026**) capturing the full EV/hybrid boom |
| **Random train/test split** allowing identical trims to leak across splits | Strict **Temporal Split** (Train: `2008–2023`, Holdout: `2024–2026`) + **5-Fold `GroupKFold`** grouped by `base_model` |
| **Point predictions only & static notebook** | Added **MAPIE 1.6 Conformal 90% Intervals**, **Live TreeSHAP**, **UMAP + native HDBSCAN**, **PSI/KS Drift**, and **Gradio 6** deployment |

## Verified 2024–2026 Out-of-Time Benchmark Results

All metrics below are evaluated strictly on unseen **2024–2026** vehicles (zero target leakage, zero pipeline warnings, `13/13 pytest` passing):

| Task / Target | Production Model | RMSE / Macro-F1 | R² / PR-AUC | Uncertainty / Calibration |
| :--- | :--- | :---: | :---: | :---: |
| **Combined Fuel Economy (`comb08`)** | LightGBM + MAPIE 1.6 (`gamma`) | **7.734 MPG** | **0.9377** | **75.23%** empirical 90% coverage |
| **City Fuel Economy (`city08`)** | LightGBM + MAPIE 1.6 (`gamma`) | **8.803 MPG** | **0.9339** | **73.02%** empirical 90% coverage |
| **Tailpipe CO2 (`co2_tailpipe_gpm`)** | LightGBM + MAPIE 1.6 (`absolute`) | **35.775 g/mi** | **0.9672** | **81.83%** empirical 90% coverage |
| **3-Class EPA GHG Tier (`Low`/`Moderate`/`Green Leader`)** | Balanced XGBoost 3 | **0.9373 Macro-F1** | **0.9802 PR-AUC** | **0.1024 Multiclass Brier** |

> **Key ML Finding — Conformal Exchangeability Under Temporal EV Shift:** Switching from constant-width (`absolute`) to heteroscedastic (`gamma`) conformal scores lifted `comb08` out-of-time coverage from **71.82% → 75.23%** by scaling bands proportionally across ICE (15–45 MPG) and EV (60–150 MPGe) regimes. The remaining gap below nominal 90% directly quantifies **non-exchangeability from post-2023 EV platform drift**—where `Green Leader` share surged 2.5× from **11.5% (2013–2023)** to **28.8% (2024–2026)**.

## Repository Structure

```text
eco-drive-ml/
├── .github/workflows/
│   ├── ci.yml                                 # Ruff lint + 13 pytest ML contract tests
│   ├── ml_pipeline.yml                        # Scheduled/manual EPA refresh, retraining, quality gates & HF sync
│   └── deploy_hf_space.yml                    # Automated Gradio 6 deployment to RS2226/eco-drive-ml
├── notebooks/
│   ├── 01_data_audit_and_features.ipynb       # PostgreSQL 18.6 + Polars EDA & dark-mode Plotly visuals
│   ├── 02_regression_stacking_conformal.ipynb # Optuna GroupKFold HPO, Stacking, MLflow & MAPIE 1.6 intervals
│   ├── 03_smartway_classification.ipynb       # 3-class GHG Tier benchmark, FrozenEstimator calibration & Brier audit
│   └── 04_unsupervised_xai_and_drift.ipynb    # UMAP + native HDBSCAN, Isolation Forest, TreeSHAP & PSI/KS drift
├── src/                                       # Reusable config, PostgreSQL/HF db, ingest, features, modeling, classification, diagnostics
├── pipelines/                                 # CLI automation: run_data_pipeline, run_training_pipeline, sync_to_hf
├── tests/                                     # Zero-leakage, temporal split, conformal bounds & drift contract tests
├── sql/schema.sql                             # Local PostgreSQL 18.6 DDL warehouse schema
├── app.py                                     # 4-tab Gradio 6 interactive ML showcase
└── pyproject.toml                             # uv Python 3.11 dependencies & Ruff config
```

## Quickstart (Local VS Code + `uv` + PostgreSQL 18.6)

```bash
# 1. Clone and install dependencies with uv
git clone https://github.com/Riddhis2226/eco-drive-ml.git
cd eco-drive-ml
uv sync

# 2. Configure local secrets (never commit .env)
cp .env.example .env

# 3. Verify lint & ML contract tests
uv run ruff check src pipelines tests app.py
uv run pytest -v

# 4. Run end-to-end data, training & Hugging Face Hub sync pipelines
uv run python -m pipelines.run_data_pipeline
uv run python -m pipelines.run_training_pipeline
uv run python -m pipelines.sync_to_hf

# 5. Launch the 4-tab Gradio 6 app locally
uv run python app.py
```
