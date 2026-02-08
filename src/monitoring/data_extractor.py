import json
from datetime import datetime

import pandas as pd

from src.db import get_connection


class ProductionDataExtractor:
    """
    Extracts production data from SQLite logs for drift analysis.
    Converts logged JSON features back into structured DataFrame.
    """

    def extract_recent_data(self, hours: int = 24, min_samples: int = 100) -> pd.DataFrame:
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT features, prediction, timestamp, model_version
            FROM production_logs
            WHERE timestamp >= datetime('now', ?)
            ORDER BY timestamp DESC
            """,
            (f"-{hours} hours",),
        )
        rows = cur.fetchall()
        conn.close()

        if len(rows) < min_samples:
            print(
                f"Warning: Only {len(rows)} samples found in last {hours} hours "
                f"(minimum: {min_samples})"
            )

        return self._parse_logs_to_dataframe(rows)

    def extract_by_date_range(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT features, prediction, timestamp, model_version
            FROM production_logs
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp
            """,
            (start_date.isoformat(), end_date.isoformat()),
        )
        rows = cur.fetchall()
        conn.close()

        print(f"Extracted {len(rows)} samples from {start_date} to {end_date}")
        return self._parse_logs_to_dataframe(rows)

    def _parse_logs_to_dataframe(self, rows) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame()

        records = []
        for row in rows:
            features_json = row["features"]
            feature_dict = (
                json.loads(features_json) if isinstance(features_json, str) else features_json
            )

            if "datetime" in feature_dict:
                feature_dict["datetime"] = pd.to_datetime(feature_dict["datetime"])

            feature_dict["prediction"] = row["prediction"]
            feature_dict["log_timestamp"] = row["timestamp"]
            feature_dict["model_version"] = row["model_version"]

            records.append(feature_dict)

        df = pd.DataFrame(records)

        from src.api.schemas import API_TO_DATASET_COLUMNS

        df = df.rename(columns=API_TO_DATASET_COLUMNS)

        return df

    def get_production_stats(self) -> dict:
        """Get statistics about production logs"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT
                COUNT(*) as total_logs,
                MIN(timestamp) as earliest,
                MAX(timestamp) as latest,
                COUNT(DISTINCT model_version) as model_versions
            FROM production_logs
            """
        )
        row = cur.fetchone()
        conn.close()

        return {
            "total_logs": row["total_logs"],
            "earliest": row["earliest"],
            "latest": row["latest"],
            "model_versions": row["model_versions"],
        }
