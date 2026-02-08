import json

from fastapi import APIRouter, Query

from src.db import get_connection

router = APIRouter()


def normalize_metadata(metadata):
    if metadata is None:
        return {}
    if isinstance(metadata, str):
        try:
            return json.loads(metadata)
        except json.JSONDecodeError:
            return {}
    return metadata


def build_alert_from_rows(rows: list[dict]) -> dict:
    row = rows[0]
    metadata = normalize_metadata(row.get("metadata"))

    drifted_features = metadata.get("drifted_features")
    if not drifted_features:
        drifted_features = [
            {
                "feature_name": r.get("feature_name"),
                "drift_score": r.get("drift_score"),
                "stattest_name": r.get("drift_metric"),
                "threshold": r.get("threshold"),
            }
            for r in rows
        ]

    drift_share = metadata.get("drift_share", 0.0)
    if drift_share is not None and drift_share <= 1:
        drift_share = drift_share * 100

    return {
        "id": str(row.get("alert_id")),
        "timestamp": row.get("timestamp"),
        "drift_detected": True,
        "drift_share": drift_share or 0.0,
        "number_of_drifted_columns": metadata.get(
            "number_of_drifted_columns", len(drifted_features)
        ),
        "total_columns": metadata.get("total_columns", len(drifted_features)),
        "drifted_features": drifted_features,
        "status": row.get("status", "active"),
    }


@router.get("/drift/alerts")
async def get_drift_alerts(limit: int = Query(50, ge=1, le=100)):
    """Get drift alert history"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT alert_id, timestamp, feature_name, drift_metric, drift_score,
               threshold, status, metadata
        FROM drift_alerts
        WHERE status = 'active'
        ORDER BY timestamp DESC
        LIMIT ?
        """,
        (limit * 10,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        key = row.get("timestamp") or "unknown"
        grouped.setdefault(key, []).append(row)

    alerts = [build_alert_from_rows(group) for group in grouped.values()]
    alerts = sorted(alerts, key=lambda a: a.get("timestamp") or "", reverse=True)[:limit]

    return {"alerts": alerts}


@router.get("/drift/latest")
async def get_latest_drift():
    """Get latest drift detection result"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT alert_id, timestamp, feature_name, drift_metric, drift_score,
               threshold, status, metadata
        FROM drift_alerts
        WHERE status = 'active'
        ORDER BY timestamp DESC
        LIMIT 50
        """
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    if not rows:
        return {"alert": None}

    latest_ts = rows[0].get("timestamp")
    group = [row for row in rows if row.get("timestamp") == latest_ts]
    return {"alert": build_alert_from_rows(group)}


@router.get("/drift/history")
async def get_drift_history(days: int = Query(7, ge=1, le=30)):
    """Get drift history for heatmap visualization"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT timestamp, feature_name, drift_score
        FROM drift_alerts
        WHERE timestamp >= datetime('now', ?)
        ORDER BY timestamp DESC
        """,
        (f"-{days} days",),
    )
    rows = cur.fetchall()
    conn.close()

    history = [
        {
            "timestamp": row["timestamp"],
            "feature": row["feature_name"],
            "drift_score": row["drift_score"],
        }
        for row in rows
    ]

    return {"history": history}


@router.post("/drift/alerts/{alert_id}/acknowledge")
async def acknowledge_drift(alert_id: str):
    """Acknowledge a drift alert"""
    conn = get_connection()
    conn.execute(
        """
        UPDATE drift_alerts
        SET status = 'acknowledged'
        WHERE timestamp = (
            SELECT timestamp FROM drift_alerts WHERE alert_id = ?
        )
        """,
        (alert_id,),
    )
    conn.commit()
    conn.close()

    return {"status": "acknowledged", "alert_id": alert_id}
