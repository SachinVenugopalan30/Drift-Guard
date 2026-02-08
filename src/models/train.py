import argparse
import logging
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import settings
from src.models.feature_engineering import (
    create_preprocessing_pipeline,
    get_feature_columns,
    prepare_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def calculate_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"rmse": rmse, "mae": mae, "r2_score": r2, "mape": mape, "mse": mse}


def select_mlflow_experiment(experiment_name: str) -> str:
    client = MlflowClient()
    tracking_uri = mlflow.get_tracking_uri()
    remote_tracking = tracking_uri.startswith("http")

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        if remote_tracking:
            try:
                client.create_experiment(
                    experiment_name, artifact_location="mlflow-artifacts:/"
                )
            except Exception:
                pass
        mlflow.set_experiment(experiment_name)
        return experiment_name

    artifact_location = experiment.artifact_location or ""
    if remote_tracking and (
        artifact_location.startswith("/") or artifact_location.startswith("file:")
    ):
        fallback_name = f"{experiment_name}-remote"
        existing = client.get_experiment_by_name(fallback_name)
        if existing is None:
            try:
                client.create_experiment(
                    fallback_name, artifact_location="mlflow-artifacts:/"
                )
            except Exception:
                pass
        mlflow.set_experiment(fallback_name)
        log.warning(
            "Experiment %s uses local artifact location %s; using %s instead. "
            "To keep the original name, delete and recreate the experiment in MLflow "
            "with artifact location mlflow-artifacts:/.",
            experiment_name,
            artifact_location,
            fallback_name,
        )
        return fallback_name

    mlflow.set_experiment(experiment_name)
    return experiment_name


def train_model(config_path: str = "config/baseline.yaml", data_path: str = None):
    config = load_config(config_path)

    log.info("=" * 60)
    log.info("BASELINE MODEL TRAINING")
    log.info("=" * 60)

    # -- Connect to MLflow --
    log.info("Connecting to MLflow at %s", settings.mlflow_tracking_uri)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    selected_experiment = select_mlflow_experiment(config["mlflow"]["experiment_name"])
    log.info("Experiment: %s", selected_experiment)

    # -- Load data --
    data_path = data_path or config["data"]["baseline_path"]
    log.info("Loading data from %s", data_path)
    t0 = time.time()
    df = pd.read_parquet(data_path)
    log.info("Loaded %s records in %.2fs", f"{len(df):,}", time.time() - t0)
    log.info("Columns: %s", list(df.columns))
    log.info("Target column: %s", config["data"]["target_column"])

    # -- Feature engineering --
    log.info("Running feature engineering pipeline...")
    t0 = time.time()
    X, y = prepare_features(df, target_col=config["data"]["target_column"])
    elapsed = time.time() - t0
    log.info("Feature engineering complete in %.2fs", elapsed)
    log.info("Feature matrix shape: %s", X.shape)
    log.info("Target shape: %s", y.shape)
    log.info(
        "Target stats  -- mean: %.2f, std: %.2f, min: %.2f, max: %.2f",
        y.mean(),
        y.std(),
        y.min(),
        y.max(),
    )

    feature_cols = get_feature_columns()
    log.info("Numeric features: %d", len(feature_cols["numeric"]))
    log.info("Binary features: %d", len(feature_cols["binary"]))

    # -- Train/val split --
    val_split = config["data"]["validation_split"]
    random_state = config["data"]["random_state"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=random_state
    )
    log.info("Train set: %s samples", f"{len(X_train):,}")
    log.info("Validation set: %s samples", f"{len(X_val):,}")

    with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as run:
        run_id = run.info.run_id
        log.info("MLflow Run ID: %s", run_id)

        mlflow.set_tags(config["mlflow"]["tags"])
        mlflow.log_param("validation_split", val_split)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("n_train_samples", len(X_train))
        mlflow.log_param("n_val_samples", len(X_val))

        # -- Build pipeline --
        model_params = config["model"]["params"]
        log.info("Model: RandomForestRegressor")
        for k, v in model_params.items():
            log.info("  %s = %s", k, v)

        mlflow.log_params({f"model_{k}": v for k, v in model_params.items()})

        preprocessor = create_preprocessing_pipeline()
        model = RandomForestRegressor(**model_params)
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", model)])

        # -- Fit --
        log.info("Fitting pipeline...")
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - t0
        log.info("Training complete in %.2fs", fit_time)
        mlflow.log_metric("fit_time_seconds", fit_time)

        # -- Evaluate training set --
        log.info("Evaluating on training set...")
        y_train_pred = pipeline.predict(X_train)
        train_metrics = calculate_metrics(y_train, y_train_pred)
        for name, value in train_metrics.items():
            mlflow.log_metric(f"train_{name}", value)
            log.info("  train_%-10s %.4f", name, value)

        # -- Evaluate validation set --
        log.info("Evaluating on validation set...")
        y_val_pred = pipeline.predict(X_val)
        val_metrics = calculate_metrics(y_val, y_val_pred)
        for name, value in val_metrics.items():
            mlflow.log_metric(f"val_{name}", value)
            log.info("  val_%-12s %.4f", name, value)

        # -- Log model artifact --
        log.info("Logging model to MLflow registry: %s", settings.model_registry_name)
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=settings.model_registry_name,
        )

        all_features = feature_cols["numeric"] + feature_cols["binary"]
        mlflow.log_dict({"features": all_features}, "feature_names.json")

        log.info("=" * 60)
        log.info("TRAINING COMPLETE")
        log.info("=" * 60)
        log.info("Validation RMSE:  %.4f", val_metrics["rmse"])
        log.info("Validation MAE:   %.4f", val_metrics["mae"])
        log.info("Validation R2:    %.4f", val_metrics["r2_score"])
        log.info("Validation MAPE:  %.2f%%", val_metrics["mape"])
        log.info("MLflow UI: %s", settings.mlflow_tracking_uri)

        return run_id, val_metrics


def main():
    parser = argparse.ArgumentParser(description="Train baseline model")
    parser.add_argument(
        "--config", type=str, default="config/baseline.yaml", help="Config file path"
    )
    parser.add_argument(
        "--data", type=str, default=None, help="Training data path (override config)"
    )
    args = parser.parse_args()
    train_model(config_path=args.config, data_path=args.data)


if __name__ == "__main__":
    main()
