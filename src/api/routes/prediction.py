import uuid
from datetime import datetime, timedelta
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from src.api.logger import ProductionLogger
from src.api.schemas import (
    API_TO_DATASET_COLUMNS,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
)
from src.config import settings
from src.models.feature_engineering import (
    LAG_PERIODS,
    create_feature_pipeline,
    get_feature_columns,
)
from src.monitoring.alert_manager import DriftAlertManager
from src.monitoring.cicd_trigger import CICDTrigger
from src.monitoring.data_extractor import ProductionDataExtractor
from src.monitoring.drift_detector_simple import SimpleDriftDetector

router = APIRouter()
production_logger = ProductionLogger()

BASELINE_PATH = "data/baseline/processed_baseline.parquet"
BASE_FEATURE_COLUMNS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]


@lru_cache(maxsize=1)
def load_baseline_raw() -> pd.DataFrame:
    df = pd.read_parquet(BASELINE_PATH)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
    return df


@lru_cache(maxsize=1)
def load_baseline_features() -> pd.DataFrame:
    baseline_df = load_baseline_raw().copy()
    feature_pipeline = create_feature_pipeline()
    return feature_pipeline.fit_transform(baseline_df)


def reading_to_dataset(reading: dict) -> dict:
    mapped = {}
    for key, value in reading.items():
        if key == "datetime":
            mapped["datetime"] = value
            continue
        mapped[API_TO_DATASET_COLUMNS.get(key, key)] = value
    return mapped


def build_forecast_frame(
    seed_rows: list[dict],
    horizon_days: int,
    baseline_means: dict,
    baseline_raw: pd.DataFrame,
) -> pd.DataFrame:
    max_lag = max(LAG_PERIODS)

    history_df = pd.DataFrame(seed_rows)
    if "datetime" in history_df.columns:
        history_df["datetime"] = pd.to_datetime(history_df["datetime"])
        history_df = history_df.sort_values("datetime").reset_index(drop=True)

    for col in BASE_FEATURE_COLUMNS:
        if col not in history_df.columns:
            history_df[col] = baseline_means.get(col)

    if len(history_df) < max_lag + 1:
        needed = max_lag + 1 - len(history_df)
        padding = baseline_raw[BASE_FEATURE_COLUMNS + ["datetime"]].tail(needed)
        history_df = pd.concat([padding, history_df], ignore_index=True)

    if "datetime" in history_df.columns:
        history_df["datetime"] = pd.to_datetime(history_df["datetime"])
        history_df = history_df.sort_values("datetime").reset_index(drop=True)

    last_row = history_df.iloc[-1].to_dict()
    last_dt = last_row.get("datetime", datetime.utcnow())

    future_rows = []
    for step in range(1, horizon_days + 1):
        next_dt = last_dt + timedelta(days=step)
        next_row = {"datetime": next_dt}
        for col in BASE_FEATURE_COLUMNS:
            next_row[col] = last_row.get(col, baseline_means.get(col))
        future_rows.append(next_row)

    return pd.concat([history_df, pd.DataFrame(future_rows)], ignore_index=True)


def baseline_forecast(
    horizon_days: int, base_dt: datetime, baseline_raw: pd.DataFrame
) -> list[ForecastPoint]:
    baseline_raw = baseline_raw.copy()
    if "datetime" in baseline_raw.columns:
        baseline_raw["datetime"] = pd.to_datetime(baseline_raw["datetime"])

    if "datetime" not in baseline_raw.columns or "C6H6(GT)" not in baseline_raw.columns:
        overall_mean = float(baseline_raw["C6H6(GT)"].mean())
        return [
            ForecastPoint(
                timestamp=base_dt + timedelta(days=step),
                prediction=overall_mean,
                method="baseline_mean",
            )
            for step in range(1, horizon_days + 1)
        ]

    baseline_raw["day_of_week"] = baseline_raw["datetime"].dt.dayofweek
    baseline_raw["hour"] = baseline_raw["datetime"].dt.hour
    grouped = (
        baseline_raw.groupby(["day_of_week", "hour"])["C6H6(GT)"]
        .mean()
        .to_dict()
    )
    overall_mean = float(baseline_raw["C6H6(GT)"].mean())

    forecasts: list[ForecastPoint] = []
    for step in range(1, horizon_days + 1):
        next_dt = base_dt + timedelta(days=step)
        key = (next_dt.dayofweek, next_dt.hour)
        prediction = float(grouped.get(key, overall_mean))
        forecasts.append(
            ForecastPoint(
                timestamp=next_dt,
                prediction=prediction,
                method="baseline_mean",
            )
        )

    return forecasts


def run_drift_check() -> dict | None:
    try:
        baseline_df = load_baseline_features()
        extractor = ProductionDataExtractor()
        production_df = extractor.extract_recent_data(hours=24, min_samples=10)

        if len(production_df) == 0:
            return None

        detector = SimpleDriftDetector(
            baseline_data=baseline_df,
            drift_threshold=settings.drift_threshold_ks_test,
            pvalue_threshold=0.05,
        )

        feature_columns = [
            "CO(GT)",
            "PT08.S1(CO)",
            "NOx(GT)",
            "PT08.S3(NOx)",
            "NO2(GT)",
            "PT08.S4(NO2)",
            "PT08.S5(O3)",
            "T",
            "RH",
            "AH",
        ]

        drift_results = detector.detect_drift(
            production_data=production_df, feature_columns=feature_columns
        )

        if drift_results.get("drift_detected", False):
            alert_manager = DriftAlertManager()
            alert_manager.create_alert(drift_results, status="active")

            trigger = CICDTrigger()
            if trigger.should_trigger_retraining(drift_results):
                trigger.trigger_local_pipeline(drift_results)

        return drift_results
    except Exception as e:
        print(f"Drift check failed: {e}")
        return None


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, api_request: Request):
    """
    Make air quality predictions.

    Args:
        request: Batch of trip features

    Returns:
        Predictions with metadata
    """
    try:
        model_manager = api_request.app.state.model_manager

        request_id = str(uuid.uuid4())
        timestamp = datetime.utcnow()

        readings_data = [reading.model_dump() for reading in request.readings]
        df = pd.DataFrame(readings_data)
        df = df.rename(columns=API_TO_DATASET_COLUMNS)
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"])

        feature_pipeline = create_feature_pipeline()
        df_features = feature_pipeline.fit_transform(df)

        feature_cols = get_feature_columns()
        all_features = (
            feature_cols["numeric"] + feature_cols["binary"] + feature_cols["categorical"]
        )
        X = df_features[all_features]

        predictions = model_manager.predict(X)

        predictions_list = predictions.tolist()

        await production_logger.log_predictions(
            request_id=request_id,
            timestamp=timestamp,
            features=readings_data,
            predictions=predictions_list,
            model_version=model_manager.model_version,
        )

        return PredictionResponse(
            predictions=predictions_list,
            model_version=str(model_manager.model_version),
            request_id=request_id,
            timestamp=timestamp,
            count=len(predictions_list),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@router.post("/forecast", response_model=ForecastResponse)
async def forecast(request: ForecastRequest, api_request: Request):
    """Generate per-request forecasts for the next X days."""
    try:
        model_manager = api_request.app.state.model_manager
        request_id = str(uuid.uuid4())
        timestamp = datetime.utcnow()

        baseline_raw = load_baseline_raw()
        baseline_means = baseline_raw[BASE_FEATURE_COLUMNS].mean().to_dict()

        seed_rows: list[dict] = []

        if request.base_reading:
            seed_rows.append(reading_to_dataset(request.base_reading.model_dump()))
        elif request.use_latest_log:
            latest_log = await production_logger.get_latest_log()
            if latest_log:
                raw_features = latest_log.get("features")
                if isinstance(raw_features, str):
                    import json

                    raw_features = json.loads(raw_features)
                seed = reading_to_dataset(raw_features)
                seed["datetime"] = latest_log.get("timestamp", timestamp)
                seed_rows.append(seed)

        if not seed_rows:
            fallback_row = baseline_raw[BASE_FEATURE_COLUMNS + ["datetime"]].tail(1)
            seed_rows.append(fallback_row.iloc[0].to_dict())

        forecast_frame = build_forecast_frame(
            seed_rows=seed_rows,
            horizon_days=request.horizon_days,
            baseline_means=baseline_means,
            baseline_raw=baseline_raw,
        )

        feature_pipeline = create_feature_pipeline()
        df_features = feature_pipeline.fit_transform(forecast_frame)

        feature_cols = get_feature_columns()
        all_features = feature_cols["numeric"] + feature_cols["binary"]
        available = [c for c in all_features if c in df_features.columns]

        if not available:
            raise ValueError("No available features for forecasting")

        X = df_features[available]
        predictions = model_manager.predict(X)

        if len(predictions) < request.horizon_days:
            base_dt = seed_rows[-1].get("datetime", timestamp)
            forecasts = baseline_forecast(request.horizon_days, base_dt, baseline_raw)
            drift_results = run_drift_check()
            drift_share = drift_results.get("drift_share") if drift_results else None
            if drift_share is not None and drift_share <= 1:
                drift_share = drift_share * 100

            return ForecastResponse(
                forecasts=forecasts,
                model_version=str(model_manager.model_version),
                request_id=request_id,
                timestamp=timestamp,
                count=len(forecasts),
                drift_checked=True,
                drift_detected=drift_results.get("drift_detected") if drift_results else None,
                drift_share=drift_share,
            )

        predictions_tail = predictions[-request.horizon_days :]
        future_times = forecast_frame.tail(request.horizon_days)["datetime"].tolist()

        forecast_points = [
            ForecastPoint(
                timestamp=forecast_dt,
                prediction=float(pred_value),
                method="model",
            )
            for forecast_dt, pred_value in zip(future_times, predictions_tail)
        ]

        drift_results = run_drift_check()

        drift_share = drift_results.get("drift_share") if drift_results else None
        if drift_share is not None and drift_share <= 1:
            drift_share = drift_share * 100

        return ForecastResponse(
            forecasts=forecast_points,
            model_version=str(model_manager.model_version),
            request_id=request_id,
            timestamp=timestamp,
            count=len(forecast_points),
            drift_checked=True,
            drift_detected=drift_results.get("drift_detected") if drift_results else None,
            drift_share=drift_share,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


@router.get("/model/info", response_model=ModelInfo)
async def get_model_info(request: Request):
    """Get information about the currently loaded model"""
    try:
        model_manager = request.app.state.model_manager
        info = model_manager.get_model_info()
        return ModelInfo(**info, status="loaded")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")
