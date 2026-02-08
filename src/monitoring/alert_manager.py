import json
from datetime import datetime

from src.db import get_connection


class DriftAlertManager:
    """
    Manages drift alerts and logs them to SQLite.
    Creates structured alerts when drift is detected.
    """

    def create_alert(
        self,
        drift_results: dict,
        status: str = "active",
    ) -> list[int] | None:
        if not drift_results.get("drift_detected", False):
            print("No drift detected, skipping alert creation")
            return None

        drifted_features = drift_results.get("drifted_features", [])

        metadata = {
            "drift_share": drift_results.get("drift_share"),
            "number_of_drifted_columns": drift_results.get("number_of_drifted_columns"),
            "total_columns": drift_results.get("total_columns"),
            "stattest": drift_results.get("stattest"),
            "drifted_features": drifted_features,
        }

        alert_ids = []
        conn = get_connection()

        for feature in drifted_features:
            cur = conn.execute(
                """
                INSERT INTO drift_alerts
                    (timestamp, feature_name, drift_metric, drift_score, threshold, status, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(),
                    feature["feature_name"],
                    feature["stattest_name"],
                    feature["drift_score"],
                    feature["threshold"],
                    status,
                    json.dumps(metadata),
                ),
            )
            alert_ids.append(cur.lastrowid)

        conn.commit()
        conn.close()

        print(f"\nCreated {len(alert_ids)} drift alerts")
        return alert_ids

    def get_active_alerts(self, limit: int = 100) -> list[dict]:
        """Get active drift alerts"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT alert_id, timestamp, feature_name, drift_metric,
                   drift_score, threshold, status, metadata
            FROM drift_alerts
            WHERE status = 'active'
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows

    def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved"""
        conn = get_connection()
        conn.execute(
            "UPDATE drift_alerts SET status = 'resolved' WHERE alert_id = ?",
            (alert_id,),
        )
        conn.commit()
        conn.close()
        print(f"Alert {alert_id} marked as resolved")

    def get_alert_summary(self) -> dict:
        """Get summary of drift alerts"""
        conn = get_connection()
        cur = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) as active_alerts,
                SUM(CASE WHEN status = 'resolved' THEN 1 ELSE 0 END) as resolved_alerts,
                COUNT(DISTINCT feature_name) as affected_features,
                MAX(timestamp) as last_alert
            FROM drift_alerts
            """
        )
        row = cur.fetchone()
        conn.close()

        return {
            "active_alerts": row["active_alerts"] or 0,
            "resolved_alerts": row["resolved_alerts"] or 0,
            "affected_features": row["affected_features"] or 0,
            "last_alert": row["last_alert"],
        }
