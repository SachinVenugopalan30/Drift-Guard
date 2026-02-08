import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LAG_SENSORS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NOx(GT)",
    "NO2(GT)",
    "PT08.S5(O3)",
    "T",
    "RH",
]

LAG_PERIODS = [1, 3, 6]
ROLLING_WINDOWS = [6, 12, 24]


class TemporalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract temporal features from the datetime column"""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["hour"] = X["datetime"].dt.hour
        X["day_of_week"] = X["datetime"].dt.dayofweek
        X["day_of_month"] = X["datetime"].dt.day
        X["month"] = X["datetime"].dt.month

        X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
        X["is_night"] = ((X["hour"] >= 22) | (X["hour"] <= 5)).astype(int)

        return X


class TimeSeriesFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Creates lag features, rolling statistics, and rate-of-change
    for the sensor columns. Drops rows with NaN introduced by
    lagging/rolling operations.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if "datetime" in X.columns:
            X = X.sort_values("datetime").reset_index(drop=True)

        for sensor in LAG_SENSORS:
            if sensor not in X.columns:
                continue

            # Forward-fill gaps in sensor readings so lag/rolling work on
            # continuous data instead of propagating NaNs everywhere.
            X[sensor] = X[sensor].ffill()

            for lag in LAG_PERIODS:
                X[f"{sensor}_lag_{lag}"] = X[sensor].shift(lag)

            for window in ROLLING_WINDOWS:
                X[f"{sensor}_roll_mean_{window}"] = (
                    X[sensor].rolling(window=window, min_periods=1).mean()
                )
                X[f"{sensor}_roll_std_{window}"] = (
                    X[sensor].rolling(window=window, min_periods=1).std()
                )

            X[f"{sensor}_roc"] = X[sensor].diff()

        # Only drop the initial rows where lag features are NaN (first 6 rows
        # from max lag period), not rows with originally-missing sensor data.
        max_lag = max(LAG_PERIODS)
        X = X.iloc[max_lag:].reset_index(drop=True)

        return X


def create_feature_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("temporal_features", TemporalFeatureExtractor()),
            ("timeseries_features", TimeSeriesFeatureEngineer()),
        ]
    )


def get_feature_columns():
    """Define feature columns for modeling"""
    base_sensors = [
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

    temporal_numeric = ["hour", "day_of_week", "day_of_month", "month"]

    lag_features = [f"{sensor}_lag_{lag}" for sensor in LAG_SENSORS for lag in LAG_PERIODS]

    rolling_features = []
    for sensor in LAG_SENSORS:
        for window in ROLLING_WINDOWS:
            rolling_features.append(f"{sensor}_roll_mean_{window}")
            rolling_features.append(f"{sensor}_roll_std_{window}")

    roc_features = [f"{sensor}_roc" for sensor in LAG_SENSORS]

    numeric_features = (
        base_sensors + temporal_numeric + lag_features + rolling_features + roc_features
    )

    binary_features = ["is_weekend", "is_night"]

    return {
        "numeric": numeric_features,
        "binary": binary_features,
    }


def create_preprocessing_pipeline():
    feature_cols = get_feature_columns()

    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_cols["numeric"]),
            ("bin", "passthrough", feature_cols["binary"]),
        ]
    )

    return preprocessor


def prepare_features(df: pd.DataFrame, target_col: str = "C6H6(GT)"):
    feature_pipeline = create_feature_pipeline()
    df_features = feature_pipeline.fit_transform(df)

    feature_cols = get_feature_columns()
    all_features = feature_cols["numeric"] + feature_cols["binary"]

    available = [c for c in all_features if c in df_features.columns]
    X = df_features[available]
    y = df_features[target_col]

    return X, y
