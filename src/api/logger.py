import json
from datetime import datetime

from src.db import get_connection


class ProductionLogger:
    """
    Logs production inference requests to SQLite for drift monitoring.
    Stores features, predictions, and metadata for each request.
    """

    async def log_predictions(
        self,
        request_id: str,
        timestamp: datetime,
        features: list[dict],
        predictions: list[float],
        model_version: str,
        inference_time_ms: float | None = None,
    ):
        try:
            conn = get_connection()
            records = []
            for feature_dict, prediction in zip(features, predictions, strict=False):
                feature_copy = feature_dict.copy()
                if "datetime" in feature_copy and isinstance(feature_copy["datetime"], datetime):
                    feature_copy["datetime"] = feature_copy["datetime"].isoformat()

                records.append(
                    (
                        request_id,
                        timestamp.isoformat(),
                        json.dumps(feature_copy),
                        float(prediction),
                        str(model_version),
                        inference_time_ms,
                    )
                )

            conn.executemany(
                """
                INSERT INTO production_logs
                    (request_id, timestamp, features, prediction, model_version, inference_time_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            conn.commit()
            conn.close()

        except Exception as e:
            print(f"Error logging predictions: {e}")
            raise

    async def get_recent_logs(self, limit: int = 100) -> list[dict]:
        """Retrieve recent production logs"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT log_id, request_id, timestamp, features, prediction,
                   model_version, inference_time_ms
            FROM production_logs
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows

    async def get_latest_log(self) -> dict | None:
        """Get the most recent production log entry"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT log_id, request_id, timestamp, features, prediction,
                   model_version, inference_time_ms
            FROM production_logs
            ORDER BY timestamp DESC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        conn.close()

        if not row:
            return None
        return dict(row)

    async def get_logs_by_date_range(self, start_date: datetime, end_date: datetime) -> list[dict]:
        """Get logs within a date range for drift analysis"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT log_id, request_id, timestamp, features, prediction,
                   model_version, inference_time_ms
            FROM production_logs
            WHERE timestamp BETWEEN ? AND ?
            ORDER BY timestamp
            """,
            (start_date.isoformat(), end_date.isoformat()),
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
