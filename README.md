<<<<<<< HEAD
<div align="center">

# EcoDrive-ML
### Fuel Economy · Emissions · EV Intelligence

**23,628 EPA vehicles. 2008–2026. Predictive models with uncertainty you can inspect.**

[**Launch Live App ↗**](https://huggingface.co/spaces/RS2226/eco-drive-ml) · [GitHub Repository](https://github.com/Riddhis2226/Eco-Drive-ML) · [Published Dataset & Model Artifacts](https://huggingface.co/datasets/RS2226/eco_drive_ml-metadata)

</div>

---

## The project at a glance

EcoDrive-ML is an end-to-end data science and MLOps platform built on official U.S. EPA vehicle data. It predicts city and combined mileage, tailpipe CO₂ emissions, and three-tier greenhouse-gas ratings from physical vehicle specifications.

| **23,628** | **2008–2026** | **17** | **15/15** |
|:---:|:---:|:---:|:---:|
| EPA vehicles | Model years | Physical / powertrain features | ML contract tests |

## What makes it different

| Challenge | Engineering response |
|---|---|
| Target leakage | Forbidden-column contract; models use physical and powertrain specifications, not derived mileage targets. |
| Vehicle-year overlap | Temporal holdout (train 2008–2023; test 2024–2026), GroupKFold by `base_model`, and unseen-family reporting. |
| EV distribution shift | Pooled and powertrain-conditional (Mondrian) conformal intervals with coverage audited by segment. |
| Unexplained predictions | CPU-backed TreeSHAP explanations in the live app. |
| Unsafe model replacement | Fail-closed quality gates; model artifacts are promoted only when all gates pass. |

## Verified out-of-time results

<sub>Evaluation on unseen 2024–2026 vehicles, as documented in the project benchmark.</sub>

| Prediction | Champion | RMSE / Macro-F1 | R² / PR-AUC | Empirical coverage / calibration |
|---|---|---:|---:|---:|
| Combined mileage (`comb08`) | LightGBM + Mondrian Conformal | **7.734 MPG** | **0.9377** | **81.53%** |
| City mileage (`city08`) | LightGBM + Mondrian Conformal | **8.803 MPG** | **0.9339** | **82.09%** |
| Tailpipe CO₂ (`co2_tailpipe_gpm`) | LightGBM + Pooled Conformal | **35.775 g/mi** | **0.9672** | **81.83%** |
| GHG tier (3-class) | Balanced XGBoost | **0.9373 Macro-F1** | **0.9802 PR-AUC** | Brier **0.1024** |

**A calibration detail worth showing:** The Green Leader share grows from **11.5%** in 2013–2023 to **28.8%** in 2024–2026. Powertrain-conditional Mondrian calibration increases mileage interval coverage to **81.53%** for combined MPG and **82.09%** for city MPG on the out-of-time set. For tailpipe CO₂, pooled absolute conformal calibration is retained.

## System architecture

```mermaid
flowchart TB
    A[("Official U.S. EPA<br/>vehicles.csv.zip<br/>2008–2026")] --> B["Ingestion & feature engineering<br/>Polars · PostgreSQL"]
    B --> C[("PostgreSQL<br/>ecodrive_ml")]
    C --> D["Research & validation<br/>EDA · Optuna · GroupKFold"]
    C --> E["Training pipeline<br/>Regression · GHG classification"]
    E --> F["Fail-closed quality gates<br/>Leakage · temporal metrics · coverage"]
    F -->|All gates pass| G["Versioned model artifacts<br/>metrics + schema"]
    F -->|Any gate fails| H["Stop promotion"]
    G --> I["Hugging Face Dataset Hub<br/>Atomic sync + retry"]
    I --> J["Gradio 6 public app<br/>CPU inference + TreeSHAP"]
    K["GitHub Actions<br/>CI · scheduled ML pipeline · CD"] --> E
    K --> J

    classDef source fill:#102A43,stroke:#38BDF8,color:#F8FAFC
    classDef process fill:#172554,stroke:#818CF8,color:#F8FAFC
    classDef safe fill:#12372A,stroke:#34D399,color:#F8FAFC
    classDef stop fill:#3B1D2A,stroke:#FB7185,color:#F8FAFC
    class A,C,I source
    class B,D,E,F,K process
    class G,J safe
    class H stop
```

## Explore the app

[**Open EcoDrive-ML on Hugging Face Spaces ↗**](https://huggingface.co/spaces/RS2226/eco-drive-ml)

<!-- Add your three actual dashboard screenshots to the repository under assets/ as dashboard_preview_1.png, dashboard_preview_2.png, dashboard_preview_3.png before enabling this 1–2–3 gallery. -->

<!--
<p align="center">
  <img src="assets/dashboard_preview_1.png" alt="EcoDrive-ML app preview 1" width="32%" />
  <img src="assets/dashboard_preview_2.png" alt="EcoDrive-ML app preview 2" width="32%" />
  <img src="assets/dashboard_preview_3.png" alt="EcoDrive-ML app preview 3" width="32%" />
</p>
-->

| App tab | What it does |
|---|---|
| **Car Efficiency & Savings** | Predict mileage, tailpipe CO₂, yearly fuel cost, GHG rating, EV / hybrid what-if comparison, TreeSHAP impact, and closest EPA vehicles. |
| **How Accurate Is Our AI?** | Out-of-time metrics, nominal vs. verified interval coverage, confusion matrix, powertrain and unseen-family breakdowns. |
| **Car Segments & Standout Models** | UMAP + HDBSCAN vehicle similarity map and Isolation Forest outlier exploration. |
| **How Cars Changed (2008–2026)** | Electrification trends and PSI feature-drift rankings. |

## MLOps that protects model quality

| Workflow | Trigger | Responsibility |
|---|---|---|
| **CI** · `ci.yml` | Push / pull request to `main` | Ruff and 15 unit / ML contract tests |
| **ML pipeline** · `ml_pipeline.yml` | Monthly schedule and manual dispatch | EPA refresh, retraining, quality gates, champion/challenger logging, Hub sync |
| **CD** · `deploy_hf_space.yml` | Relevant app / source changes on `main` | Deploy app updates to Hugging Face Space |

**Promotion gates:** combined mileage out-of-time R² ≥ 0.85; nominal 90% combined-mileage interval empirical coverage ≥ 0.72; GHG-tier Macro-F1 ≥ 0.88. Artifacts are written and synced only after every gate passes.

## Technology

| Layer | Stack |
|---|---|
| Data & storage | Python 3.11, Polars, Pandas, PostgreSQL, SQLAlchemy, Psycopg |
| Modeling | LightGBM, XGBoost, CatBoost, scikit-learn, Optuna |
| Uncertainty & tracking | MAPIE, Mondrian Conformal Calibration, MLflow |
| Explainability & diagnostics | SHAP TreeExplainer, UMAP, HDBSCAN, Isolation Forest, PSI / KS |
| App & deployment | Gradio 6, Plotly, Hugging Face Spaces, Hugging Face Hub |
| Quality & automation | GitHub Actions, Ruff, pytest, `uv` |

## Run locally

**Prerequisites:** Python 3.11 and `uv`. PostgreSQL is used by the data pipeline; configure the local environment in `.env`.

```bash
git clone https://github.com/Riddhis2226/Eco-Drive-ML.git
cd Eco-Drive-ML
uv sync
cp .env.example .env

# Quality checks
uv run ruff check src pipelines tests app.py
uv run pytest -v

# End-to-end data and model pipelines
uv run python -m pipelines.run_data_pipeline
uv run python -m pipelines.run_training_pipeline
uv run python -m pipelines.sync_to_hf

# Launch the Gradio app
uv run python app.py
```

## Data definitions & interpretation

- **Source:** Official U.S. EPA Fuel Economy Data, filtered to model years 2008–2026.
- **Mileage:** EPA `city08` and `comb08` are MPG for liquid-fuel vehicles and MPGe for BEVs.
- **Tailpipe CO₂:** `co2_tailpipe_gpm` is direct tailpipe emissions in grams per mile; BEVs have 0 g/mi under this tailpipe-only measure. Upstream electricity emissions are outside this metric.
- **GHG tier:** EPA `ghgScore` mapped to Low (1–4), Moderate (5–7), and Green Leader (8–10), for the 2013–2026 non-null cohort.
- **Evaluation:** Results are retrospective out-of-time measurements, not a guarantee of future performance. Conformal coverage is empirically audited and can vary across powertrain and model-family segments.

## Project structure

```text
Eco-Drive-ML/
├── .github/workflows/   # CI · scheduled ML pipeline · deployment
├── notebooks/           # Data audit · regression/conformal · GHG · XAI/drift
├── src/                 # Config · DB · ingestion · features · models · diagnostics
├── pipelines/           # Data · training · Hugging Face sync
├── tests/               # Feature and ML contract tests
├── models/              # Versioned metrics and model artifacts
├── sql/schema.sql       # PostgreSQL schema
├── app.py               # Gradio 6 application
├── requirements.txt
├── pyproject.toml
└── .env.example
```

---

<div align="center">

**Built by Riddhima Singh**

[GitHub](https://github.com/Riddhis2226) · [Hugging Face](https://huggingface.co/RS2226)

[**Try the live EcoDrive-ML app ↗**](https://huggingface.co/spaces/RS2226/eco-drive-ml)

</div>
=======
...
>>>>>>> ccdc9a077b4c10555782776ca8f7bd500947192d
