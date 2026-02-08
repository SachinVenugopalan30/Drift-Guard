import os
import sqlite3

from src.config import settings

SCHEMA = """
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

CREATE INDEX IF NOT EXISTS idx_production_logs_timestamp ON production_logs(timestamp);
CREATE INDEX IF NOT EXISTS idx_production_logs_model_version ON production_logs(model_version);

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

CREATE INDEX IF NOT EXISTS idx_drift_alerts_timestamp ON drift_alerts(timestamp);
CREATE INDEX IF NOT EXISTS idx_drift_alerts_status ON drift_alerts(status);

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

CREATE INDEX IF NOT EXISTS idx_model_deployments_version ON model_deployments(model_version);
CREATE INDEX IF NOT EXISTS idx_model_deployments_status ON model_deployments(deployment_status);
"""


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.sqlite_db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    os.makedirs(os.path.dirname(settings.sqlite_db_path) or ".", exist_ok=True)
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.close()
