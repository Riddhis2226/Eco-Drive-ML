# EcoDrive-ML — Fuel Economy, Emissions & EV Intelligence Platform (2008–2026)

[CI — Lint \& ML Contract Tests](https://www.google.com/search?q=https://github.com/Riddhis2226/eco-drive-ml/actions/workflows/ci.yml)
[CD — Deploy to HF Spaces](https://www.google.com/search?q=https://github.com/Riddhis2226/eco-drive-ml/actions/workflows/deploy_hf_space.yml)
[Live Space](https://www.google.com/search?q=https://huggingface.co/spaces/RS2226/eco-drive-ml)
[Direct App](https://www.google.com/search?q=https://rs2226-eco-drive-ml.hf.space)
[](https://huggingface.co/datasets/RS2226/eco_drive_ml-metadata)
[](https://www.python.org/)
[](https://docs.astral.sh/uv/)
[](https://docs.astral.sh/ruff/)

**EcoDrive-ML** is an end-to-end **Data Science, Predictive Modeling, Conformal Uncertainty, and MLOps** platform built on **23,628 official US EPA vehicles (model years 2008–2026)**. It predicts city/combined mileage, tailpipe CO2 emissions, and 3-tier greenhouse gas (GHG) ratings strictly from physical vehicle specifications—eliminating target leakage, auditing uncertainty calibration by powertrain and unseen model families under EV distribution shift, and serving instant CPU-backed TreeSHAP explanations in a live public web app.

- **Live Web App (Full-Screen):** https://www.google.com/search?q=https://rs2226-eco-drive-ml.hf.space
- **Hugging Face Space:** https://www.google.com/search?q=https://huggingface.co/spaces/RS2226/eco-drive-ml
- **Published Dataset & Model Artifacts:** https://huggingface.co/datasets/RS2226/eco_drive_ml-metadata

---

## System Architecture

EcoDrive-ML separates exploratory research, reproducible pipelines, and automated cloud deployment into three clean layers:

```mermaid
flowchart LR
    EPA["US EPA vehicles.csv.zip (2008-2026)"] --> Ingest["pipelines/run_data_pipeline.py"]
    Ingest --> PG["Local PostgreSQL 18.6 (ecodrive_ml)"]
    PG --> NB["4 Research Notebooks (EDA, Optuna, Calibration, SHAP/Drift)"]
    PG --> Train["pipelines/run_training_pipeline.py (Fail-Closed Gates)"]
    Train --> Sync["pipelines/sync_to_hf.py (Atomic Commit + Retry)"]
    Sync --> HFData["HF Dataset (RS2226/eco_drive_ml-metadata)"]
    HFData --> Space["Live Gradio 6 App (RS2226/eco-drive-ml)"]
    GH["GitHub Actions (CI · CT · CD)"] --> Space
```

---

## Engineering Audit: v1 Capstone → v2.1 Production Platform

This repository is a ground-up engineering rebuild of an earlier 2008–2018 EPA Fuel Economy capstone, resolving five structural data-science and deployment gaps:

| v1 Capstone Limitation | v2.1 Production Upgrade in EcoDrive-ML |
| :--- | :--- |
| **Target leakage (`R² = 0.997`)** from using derived `Cmb MPG` and `Hwy MPG` to predict `City MPG` | Enforced a `FORBIDDEN_LEAKAGE_COLUMNS` contract verified by `pytest`; all models train strictly on 17 physical/powertrain specifications |
| **43% data loss** (2008–2012 wiped out by `dropna` on `Comb CO2`) | Ingested consolidated official US EPA `vehicles.csv.zip` (**23,628 vehicles, 2008–2026**) capturing the full hybrid and EV transition |
| **Random train/test split** allowing identical vehicle trims across splits | Enforced a strict **temporal holdout** (Train: `2008–2023`, Test: `2024–2026`) with **5-fold `GroupKFold`** by `base_model` plus separate **unseen-family** holdout reporting |
| **Point predictions only in a static notebook** | Added **Pooled vs. Mondrian (Powertrain-Conditional) Conformal Intervals**, **calibrated 3-class XGBoost**, **cached live TreeSHAP**, **UMAP + HDBSCAN**, and **PSI/KS drift** |
| **Unverified model overwrites** | Fail-closed quality gates (artifacts are promoted only after all gates pass), `schema_version` compatibility checks, and champion-vs-challenger delta logging |

---

## EPA Target & GHG Tier Definitions

Because EPA's consolidated dataset spans conventional ICE vehicles, hybrids/PHEVs, and battery-electric vehicles (BEVs), target scales are documented explicitly:

- **`comb08` & `city08` (MPG / MPGe):** Official EPA combined and city ratings. Liquid-fuel vehicles are measured in miles per gallon (**MPG**); BEVs are reported in miles per gallon of gasoline equivalent (**MPGe**, where `33.7 kWh = 1 gallon` of gasoline). For PHEVs, `comb08` / `city08` reflect the primary fuel rating while `is_ev_or_phev`, `has_ev_motor`, and `charge240` capture electrification specs.
- **`co2_tailpipe_gpm` (g/mi):** Direct EPA tailpipe CO2 emissions in grams per mile. BEVs have exact `0 g/mi` tailpipe emissions (upstream electricity-grid lifecycle emissions are outside EPA's tailpipe metric).
- **`ghg_tier` (3-Class Official EPA Score Mapping):** Constructed deterministically from EPA's official `1–10` `ghgScore` (`2013–2026`, non-null cohort): `1–4` → **Low** (*High Emissions* in UI), `5–7` → **Moderate** (*Balanced*), `8–10` → **Green Leader** (*Eco Leader*).

---

## Verified 2024–2026 Out-of-Time Benchmark Results

All metrics below are evaluated strictly on unseen **2024–2026** vehicles (`15/15 pytest` contract tests passing, zero Ruff lint issues, zero pipeline warnings):

| Prediction Target | Champion Model | Out-of-Time RMSE / Macro-F1 | Out-of-Time R² / PR-AUC | Uncertainty / Calibration |
| :--- | :--- | :---: | :---: | :--- |
| **Combined Mileage (`comb08`)** | LightGBM + Mondrian Conformal (`gamma`) | **7.734 MPG** (`MAE 4.1`) | **0.9377** | **81.53%** empirical coverage *(up from 75.23% pooled)* |
| **City Mileage (`city08`)** | LightGBM + Mondrian Conformal (`gamma`) | **8.803 MPG** (`MAE 4.5`) | **0.9339** | **82.09%** empirical coverage *(up from 73.02% pooled)* |
| **Tailpipe CO2 (`co2_tailpipe_gpm`)** | LightGBM + Pooled Conformal (`absolute`) | **35.775 g/mi** (`MAE 22`) | **0.9672** | **81.83%** empirical coverage *(auto-selected over 80.84% Mondrian)* |
| **3-Class GHG Tier (`Low` / `Moderate` / `Green Leader`)** | Balanced XGBoost 3 | **0.9373 Macro-F1** (`93.63%` Bal. Acc.) | **0.9802 PR-AUC** | **0.1024 Multiclass Brier** (`0.1840` Log Loss) |

### Key Data Science Findings
- **Conformal Exchangeability Under EV Shift:** Standard split conformal prediction assumes exchangeability, which breaks under rapid electrification (`Green Leader` share jumped 2.5× from **11.5%** in `2013–2023` to **28.8%** in `2024–2026`). Switching from `absolute` to heteroscedastic `gamma` scores lifted pooled `comb08` coverage from **71.82% → 75.23%**, and adding **v2.1 Mondrian (powertrain-conditional) conformal calibration** (`ICE`, `Hybrid / PHEV`, `BEV`) lifted 2024–2026 empirical coverage to **81.53%** on `comb08` (+6.3 pp) and **82.09%** on `city08` (+9.1 pp)—while automatically keeping pooled `absolute` (**81.83%** vs. 80.84%) on `co2_tailpipe_gpm`. Per-powertrain and brand-new unseen-family metrics are logged in `models/metrics.json` and surfaced in Tab 2.
- **Calibration Audit:** Post-hoc temporal calibration (`FrozenEstimator` + isotonic/sigmoid) was benchmarked directly against raw class-balanced XGBoost 3 probabilities; uncalibrated XGBoost 3 achieved the lowest out-of-time Multiclass Brier Score (`0.1024`) and was automatically promoted.

---

## Interactive Web Application (Gradio 6)

The live public app (`app.py`) translates every model output into plain, public-friendly insights with a full-page **Light / Dark Mode toggle**, transparent nominal vs. verified coverage labels, and instant CPU inference (cached `shap.TreeExplainer` loaded once at startup):

1. **Car Efficiency & Savings Calculator:** Select specs or one-click presets (*EV Sedan*, *Hybrid*, *Turbo Compact*, *V8 SUV*) to get combined/city mileage with nominal 90% ranges (and verified segment coverage), yearly fuel cost, tailpipe CO2, Eco Rating confidence breakdown, a **What-If EV / Hybrid upgrade comparison**, a **live TreeSHAP feature-impact chart**, and **5 closest real EPA vehicles**.
2. **How Accurate Is Our AI?:** Displays verified 2024–2026 out-of-time accuracy, nominal 90% actual hit rates, the 3-class Eco Rating confusion matrix, and the **Powertrain (`ICE` / `Hybrid-PHEV` / `BEV`) & Brand-New Model Family** breakdown table.
3. **Car Segments & Standout Models:** Interactive **UMAP + HDBSCAN** powertrain similarity map (5,000 sampled vehicles) with cluster filtering and the **Top 20 Isolation Forest** record-setting/unusual vehicles.
4. **How Cars Changed (2008–2026):** Fleet electrification trends and **Population Stability Index (PSI)** drift rankings showing which vehicle specs shifted most after 2023.

---

## MLOps Automation & Governance (CI / CT / CD)

| Workflow | Trigger | Automated Responsibility |
| :--- | :--- | :--- |
| `.github/workflows/ci.yml` | Every push & PR to `main` | Runs `ruff check` and `pytest -v` (15 unit & ML contract tests: zero-leakage guard, transmission parsing, temporal split, pooled & Mondrian conformal bounds, segment/unseen-family evaluators, drift schema) |
| `.github/workflows/ml_pipeline.yml` | Monthly schedule (`1st of month`) & manual dispatch | Downloads fresh EPA data, retrains all models, enforces fail-closed quality gates, records champion-vs-challenger deltas, and syncs updated artifacts to `RS2226/eco_drive_ml-metadata` |
| `.github/workflows/deploy_hf_space.yml` | Push to `main` (`app.py`, `src/**`, `requirements.txt`, `models/metrics.json`) | Atomically syncs application code to Hugging Face Space `RS2226/eco-drive-ml` |

**Fail-Closed Model Promotion Gates (`pipelines/run_training_pipeline.py`):**
- `comb08` out-of-time $R^2 \ge 0.85$
- `comb08` nominal 90% empirical coverage $\ge 0.72$ *(temporal-shift floor; empirical coverage & width are surfaced transparently in both `metrics.json` and the UI)*
- `ghg_tier` out-of-time Macro-F1 $\ge 0.88$

Models are staged in memory and written to `models/` **only after** `all_gates_passed == True`. Any gate failure raises a non-zero exit code before overwriting artifacts on disk or syncing to Hugging Face Hub. `app.py` also validates `feature_schema` compatibility from `models/metrics.json` on startup.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data & Storage** | Python `3.11`, `uv`, Polars `2.2`, Pandas `3.1`, PostgreSQL `18.6` (`ecodrive_ml`), SQLAlchemy `2.1`, Psycopg `3.3`, Hugging Face Hub Datasets |
| **Modeling & Uncertainty** | LightGBM `4.7`, XGBoost `3.2`, CatBoost `1.2`, scikit-learn `1.9`, Optuna `5.1`, MAPIE `1.6`, Mondrian Conformal Calibration, MLflow `3.18` |
| **Explainability & Unsupervised** | SHAP `0.51` (TreeSHAP), UMAP `0.6`, native `sklearn.cluster.HDBSCAN`, Isolation Forest, SciPy KS-Test & PSI |
| **App & Visualization** | Gradio `6.32` (Light/Dark CSS tokens), Plotly `7.2`, Hugging Face Spaces |
| **Engineering & MLOps** | GitHub Actions (`CI` / `CT` / `CD`), Ruff `0.17`, pytest `9.2` |

---

## Repository Structure

```text
eco-drive-ml/
├── .github/workflows/
│   ├── ci.yml                                 # Ruff lint + 15 pytest ML contract tests
│   ├── ml_pipeline.yml                        # Scheduled/manual EPA refresh, retraining, fail-closed gates & HF sync
│   └── deploy_hf_space.yml                    # Automated Gradio 6 deployment to RS2226/eco-drive-ml
├── notebooks/
│   ├── 01_data_audit_and_features.ipynb       # PostgreSQL 18.6 + Polars EDA & interactive Plotly visuals
│   ├── 02_regression_stacking_conformal.ipynb # Optuna GroupKFold HPO, Stacking, MLflow & MAPIE 1.6 intervals
│   ├── 03_smartway_classification.ipynb       # 3-class GHG Tier benchmark, FrozenEstimator calibration & Brier audit
│   └── 04_unsupervised_xai_and_drift.ipynb    # UMAP + native HDBSCAN, Isolation Forest, TreeSHAP & PSI/KS drift
├── src/
│   ├── config.py                              # Paths, temporal split rules, leakage guards & quality gate thresholds
│   ├── db.py                                  # PostgreSQL 18.6 engine & HF Hub fallback loaders
│   ├── ingest.py                              # Official US EPA vehicles.csv.zip ingestion (2008-2026)
│   ├── features.py                            # Deterministic feature engineering & zero-leakage validation
│   ├── modeling.py                            # GroupKFold HPO, Stacking, Pooled & Mondrian Conformal, Segment/Unseen-Family audits
│   ├── classification.py                      # Balanced 3-class GHG models & probability calibration
│   └── diagnostics.py                         # UMAP + HDBSCAN, Isolation Forest, TreeSHAP & PSI/KS drift
├── pipelines/
│   ├── run_data_pipeline.py                   # Ingest EPA data -> PostgreSQL 18.6 & Parquet exports
│   ├── run_training_pipeline.py               # Train, compare Pooled vs Mondrian, enforce fail-closed gates & log to PG
│   └── sync_to_hf.py                          # Atomic Hugging Face Hub dataset sync with exponential-backoff retry
├── tests/
│   ├── test_features.py                       # Zero-leakage, transmission parser & temporal split tests
│   └── test_ml_contracts.py                   # Pooled & Mondrian conformal bounds, segment/unseen-family & drift tests
├── sql/schema.sql                             # Local PostgreSQL 18.6 DDL warehouse schema
├── app.py                                     # 4-tab Light/Dark Gradio 6 public web app
├── requirements.txt                           # Runtime dependencies for Hugging Face Spaces
├── pyproject.toml                             # uv Python 3.11 dependencies & Ruff configuration
└── .env.example                               # Template for local DATABASE_URL & HF_TOKEN (never commit .env)
```

---

## Quickstart (Local Setup)

```bash
# 1. Clone the repository and install dependencies with uv
git clone https://github.com/Riddhis2226/eco-drive-ml.git
cd eco-drive-ml
uv sync

# 2. Configure local environment variables (never commit .env)
cp .env.example .env

# 3. Verify code quality and all 15 ML contract tests
uv run ruff check src pipelines tests app.py
uv run pytest -v

# 4. Run end-to-end data ingestion, model training & HF Hub artifact sync
uv run python -m pipelines.run_data_pipeline
uv run python -m pipelines.run_training_pipeline
# On Windows CMD before syncing to Hugging Face Hub: set HF_HUB_DISABLE_XET=1
uv run python -m pipelines.sync_to_hf

# 5. Launch the Gradio 6 web app locally
uv run python app.py
```

---

## Data Source & Author

- **Dataset:** Official U.S. Environmental Protection Agency (EPA) Fuel Economy Data ([fueleconomy.gov/feg/epadata/vehicles.csv.zip](https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip)), filtered to model years `2008–2026`.
- **Author:** Riddhima Singh ([@Riddhis2226](https://github.com/Riddhis2226) · [Hugging Face @RS2226](https://huggingface.co/RS2226))