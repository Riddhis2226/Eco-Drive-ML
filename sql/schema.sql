-- EcoDrive-ML PostgreSQL Schema (Local Warehouse)
-- Run once after creating the `ecodrive_ml` database:
--   psql -U postgres -d ecodrive_ml -f sql/schema.sql

CREATE TABLE IF NOT EXISTS raw_epa_vehicles (
    vehicle_id INTEGER PRIMARY KEY,
    year INTEGER NOT NULL,
    make TEXT NOT NULL,
    model TEXT NOT NULL,
    base_model TEXT,
    vclass TEXT,
    drive TEXT,
    trany TEXT,
    fuel_type TEXT,
    fuel_type1 TEXT,
    fuel_type2 TEXT,
    atv_type TEXT,
    displ DOUBLE PRECISION,
    cylinders DOUBLE PRECISION,
    t_charger TEXT,
    s_charger TEXT,
    start_stop TEXT,
    ev_motor TEXT,
    phev_blended BOOLEAN,
    charge240 DOUBLE PRECISION,
    range_a TEXT,
    city08 DOUBLE PRECISION,
    highway08 DOUBLE PRECISION,
    comb08 DOUBLE PRECISION,
    co2_tailpipe_gpm DOUBLE PRECISION,
    ghg_score INTEGER,
    fe_score INTEGER,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ml_features (
    vehicle_id INTEGER PRIMARY KEY,
    year INTEGER NOT NULL,
    make TEXT NOT NULL,
    base_model TEXT NOT NULL,
    vclass TEXT NOT NULL,
    drive_clean TEXT NOT NULL,
    fuel_primary TEXT NOT NULL,
    trans_type TEXT NOT NULL,
    gear_count DOUBLE PRECISION,
    displ DOUBLE PRECISION,
    cylinders DOUBLE PRECISION,
    displ_per_cyl DOUBLE PRECISION,
    is_turbo INTEGER NOT NULL,
    is_supercharged INTEGER NOT NULL,
    has_start_stop INTEGER NOT NULL,
    is_dual_fuel INTEGER NOT NULL,
    is_ev_or_phev INTEGER NOT NULL,
    has_ev_motor INTEGER NOT NULL,
    charge240 DOUBLE PRECISION,
    years_since_2008 INTEGER NOT NULL,
    split_set TEXT NOT NULL,
    city08 DOUBLE PRECISION NOT NULL,
    highway08 DOUBLE PRECISION NOT NULL,
    comb08 DOUBLE PRECISION NOT NULL,
    co2_tailpipe_gpm DOUBLE PRECISION,
    ghg_score INTEGER,
    ghg_tier TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_metrics (
    run_id TEXT NOT NULL,
    task TEXT NOT NULL,
    model_name TEXT NOT NULL,
    split_name TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS drift_audit (
    feature_name TEXT NOT NULL,
    feature_type TEXT NOT NULL,
    train_window TEXT NOT NULL,
    test_window TEXT NOT NULL,
    psi DOUBLE PRECISION,
    ks_statistic DOUBLE PRECISION,
    ks_pvalue DOUBLE PRECISION,
    drift_flag TEXT NOT NULL,
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ml_features_year ON ml_features (year);
CREATE INDEX IF NOT EXISTS idx_ml_features_split ON ml_features (split_set);
CREATE INDEX IF NOT EXISTS idx_ml_features_make ON ml_features (make);
CREATE INDEX IF NOT EXISTS idx_ml_features_ghg_tier ON ml_features (ghg_tier);