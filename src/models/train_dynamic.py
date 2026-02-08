import argparse

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import settings
from src.models.dataset_config import DatasetConfig, DatasetValidator
from src.models.feature_engineering_dynamic import (
    create_dynamic_preprocessing_pipeline,
    prepare_features_dynamic,
)


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML"""
    with open(config_path) as f:
        return yaml.safe_load(f)


def calculate_metrics(y_true, y_pred) -> dict:
    """Calculate regression metrics"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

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
        print(
            f"Warning: Experiment {experiment_name} uses local artifact location "
            f"{artifact_location}; using {fallback_name} instead. To keep the "
            "original name, delete and recreate the experiment in MLflow with "
            "artifact location mlflow-artifacts:/."
        )
        return fallback_name

    mlflow.set_experiment(experiment_name)
    return experiment_name


def get_model(model_config: dict):
    """Get model instance based on configuration"""
    model_type = model_config.get("algorithm", "RandomForestRegressor")
    params = model_config.get("params", {})

    if model_type == "RandomForestRegressor":
        return RandomForestRegressor(**params)
    elif model_type == "LinearRegression":
        return LinearRegression(**params)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def train_model_dynamic(config_path: str = "config/baseline.yaml", data_path: str = None):
    """
    Train model using dynamic feature engineering that works with any dataset.

    Args:
        config_path: Path to configuration YAML
        data_path: Path to training data (overrides config if provided)
    """
    config = load_config(config_path)
    dataset_config = DatasetConfig.from_dict(config)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    selected_experiment = select_mlflow_experiment(config["mlflow"]["experiment_name"])

    print("=" * 80)
    print("DYNAMIC MODEL TRAINING")
    print("=" * 80)
    print(f"Experiment: {selected_experiment}")

    data_path = data_path or config["data"]["baseline_path"]
    print(f"\nLoading data from {data_path}")

    if data_path.endswith(".parquet"):
        df = pd.read_parquet(data_path)
    elif data_path.endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")

    print(f"Loaded {len(df):,} records with {len(df.columns)} columns")

    print("\nValidating dataset...")
    validation_result = DatasetValidator.validate_dataset(df, dataset_config)
    DatasetValidator.print_validation_report(validation_result)

    if not validation_result["valid"]:
        raise ValueError("Dataset validation failed. Please fix errors before training.")

    print("\nEngineering features (dynamic mode)...")
    X, y, column_types = prepare_features_dynamic(df, dataset_config)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)[:10]}{'...' if len(X.columns) > 10 else ''}")

    val_split = config["data"]["validation_split"]
    random_state = config["data"]["random_state"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=random_state
    )

    print(f"\nTrain set: {len(X_train):,} samples")
    print(f"Validation set: {len(X_val):,} samples")

    with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as run:
        run_id = run.info.run_id
        print(f"\nMLflow Run ID: {run_id}")

        mlflow.set_tags(config["mlflow"]["tags"])
        mlflow.set_tag("training_mode", "dynamic")
        mlflow.set_tag("dataset_path", data_path)

        mlflow.log_param("validation_split", val_split)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("n_train_samples", len(X_train))
        mlflow.log_param("n_val_samples", len(X_val))
        mlflow.log_param("n_numeric_features", validation_result["n_numeric"])
        mlflow.log_param("n_categorical_features", validation_result["n_categorical"])
        mlflow.log_param("target_column", dataset_config.target_column)

        preprocessor = create_dynamic_preprocessing_pipeline(dataset_config, column_types)
        model = get_model(config["model"])

        model_params = config["model"].get("params", {})
        mlflow.log_params({f"model_{k}": v for k, v in model_params.items()})

        print("\nBuilding pipeline...")
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", model)])

        print("Training model...")
        pipeline.fit(X_train, y_train)

        print("\nEvaluating on training set...")
        y_train_pred = pipeline.predict(X_train)
        train_metrics = calculate_metrics(y_train, y_train_pred)

        for metric_name, metric_value in train_metrics.items():
            mlflow.log_metric(f"train_{metric_name}", metric_value)
            print(f"  train_{metric_name}: {metric_value:.4f}")

        print("\nEvaluating on validation set...")
        y_val_pred = pipeline.predict(X_val)
        val_metrics = calculate_metrics(y_val, y_val_pred)

        for metric_name, metric_value in val_metrics.items():
            mlflow.log_metric(f"val_{metric_name}", metric_value)
            print(f"  val_{metric_name}: {metric_value:.4f}")

        print("\nLogging model to MLflow...")
        mlflow.sklearn.log_model(
            pipeline, artifact_path="model", registered_model_name=settings.model_registry_name
        )

        mlflow.log_dict({"features": list(X.columns)}, "feature_names.json")
        mlflow.log_dict(column_types, "column_types.json")

        print(f"\nModel logged to MLflow Model Registry: {settings.model_registry_name}")
        print(f"MLflow UI: {settings.mlflow_tracking_uri}")

        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)
        print(f"\nValidation RMSE: {val_metrics['rmse']:.4f}")
        print(f"Validation MAE: {val_metrics['mae']:.4f}")
        print(f"Validation R²: {val_metrics['r2_score']:.4f}")
        print(f"Validation MAPE: {val_metrics['mape']:.2f}%")

        return run_id, val_metrics


def main():
    parser = argparse.ArgumentParser(description="Train model with dynamic feature engineering")
    parser.add_argument(
        "--config", type=str, default="config/baseline.yaml", help="Config file path"
    )
    parser.add_argument(
        "--data", type=str, default=None, help="Training data path (override config)"
    )

    args = parser.parse_args()

    train_model_dynamic(config_path=args.config, data_path=args.data)


if __name__ == "__main__":
    main()
