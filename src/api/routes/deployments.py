import json

from fastapi import APIRouter, Query

from src.db import get_connection

router = APIRouter()


def normalize_metrics(metrics):
    if metrics is None:
        return {}
    if isinstance(metrics, str):
        try:
            return json.loads(metrics)
        except json.JSONDecodeError:
            return {}
    return metrics


@router.get("/deployments")
async def get_deployments(limit: int = Query(10, ge=1, le=50)):
    """Get deployment history"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT deployment_id, model_version, mlflow_run_id, git_commit_hash,
               deployed_at, deployment_status, metrics
        FROM model_deployments
        ORDER BY deployed_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()

    deployments = []
    for row in rows:
        deployments.append(
            {
                "id": str(row["deployment_id"]),
                "model_version": row["model_version"],
                "mlflow_run_id": row["mlflow_run_id"],
                "git_commit_hash": row["git_commit_hash"],
                "deployment_status": row["deployment_status"],
                "deployed_at": row["deployed_at"],
                "metrics": normalize_metrics(row["metrics"]),
            }
        )

    return {"deployments": deployments}


@router.get("/deployments/current")
async def get_current_deployment():
    """Get current active deployment"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT deployment_id, model_version, mlflow_run_id, git_commit_hash,
               deployed_at, deployment_status, metrics
        FROM model_deployments
        WHERE deployment_status = 'active'
        ORDER BY deployed_at DESC
        LIMIT 1
        """
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return {"deployment": None}

    return {
        "deployment": {
            "id": str(row["deployment_id"]),
            "model_version": row["model_version"],
            "mlflow_run_id": row["mlflow_run_id"],
            "git_commit_hash": row["git_commit_hash"],
            "deployment_status": row["deployment_status"],
            "deployed_at": row["deployed_at"],
            "metrics": normalize_metrics(row["metrics"]),
        }
    }


@router.get("/deployments/history")
async def get_deployment_history(days: int = Query(30, ge=1, le=90)):
    """Get deployment history over time"""
    conn = get_connection()
    cur = conn.execute(
        """
        SELECT deployed_at, model_version, metrics
        FROM model_deployments
        WHERE deployed_at >= datetime('now', ?)
        ORDER BY deployed_at DESC
        """,
        (f"-{days} days",),
    )
    rows = cur.fetchall()
    conn.close()

    history = []
    for row in rows:
        metric_dict = normalize_metrics(row["metrics"])
        history.append(
            {
                "timestamp": row["deployed_at"],
                "model_version": row["model_version"],
                "rmse": metric_dict.get("rmse") or metric_dict.get("val_rmse"),
                "mae": metric_dict.get("mae") or metric_dict.get("val_mae"),
                "r2_score": metric_dict.get("r2_score")
                or metric_dict.get("val_r2")
                or metric_dict.get("val_r2_score"),
            }
        )

    return {"history": history}
