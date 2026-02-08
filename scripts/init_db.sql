-- DriftGuard SQLite schema reference
-- Actual initialization happens in src/db.py via init_db()

CREATE TABLE IF NOT EXISTS feature_catalog (
    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
    feature_name TEXT UNIQUE NOT NULL,
    feature_type TEXT NOT NULL,
    transformation_logic TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS production_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    timestamp TEXT DEFAULT (datetime('now')),
    features TEXT NOT NULL,
    prediction REAL,
    model_version TEXT,
    inference_time_ms REAL
);

CREATE TABLE IF NOT EXISTS drift_alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT DEFAULT (datetime('now')),
    feature_name TEXT,
    drift_metric TEXT,
    drift_score REAL,
    threshold REAL,
    status TEXT DEFAULT 'active',
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS model_deployments (
    deployment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version TEXT NOT NULL,
    mlflow_run_id TEXT,
    git_commit_hash TEXT,
    dvc_data_version TEXT,
    deployed_at TEXT DEFAULT (datetime('now')),
    deployment_status TEXT DEFAULT 'active',
    metrics TEXT
);
