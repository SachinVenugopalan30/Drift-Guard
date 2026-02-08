
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.dataset_config import DatasetAnalyzer, DatasetConfig


class DynamicTemporalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract temporal features from datetime columns.
    Works with any datetime column, not just pickup_datetime.
    """

    def __init__(self, datetime_column: str | None = None):
        self.datetime_column = datetime_column
        self.detected_datetime_column = None

    def fit(self, X, y=None):
        if self.datetime_column is None:
            for col in X.columns:
                if pd.api.types.is_datetime64_any_dtype(X[col]):
                    self.detected_datetime_column = col
                    break
        else:
            self.detected_datetime_column = self.datetime_column

        return self

    def transform(self, X):
        X = X.copy()

        if self.detected_datetime_column is None:
            return X

        dt_col = self.detected_datetime_column

        if dt_col not in X.columns:
            return X

        if not pd.api.types.is_datetime64_any_dtype(X[dt_col]):
            try:
                X[dt_col] = pd.to_datetime(X[dt_col])
            except Exception:
                return X

        X["hour"] = X[dt_col].dt.hour
        X["day_of_week"] = X[dt_col].dt.dayofweek
        X["day_of_month"] = X[dt_col].dt.day
        X["month"] = X[dt_col].dt.month

        X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
        X["is_peak_morning"] = ((X["hour"] >= 7) & (X["hour"] <= 9)).astype(int)
        X["is_peak_evening"] = ((X["hour"] >= 17) & (X["hour"] <= 19)).astype(int)
        X["is_peak_hour"] = (X["is_peak_morning"] | X["is_peak_evening"]).astype(int)
        X["is_night"] = ((X["hour"] >= 22) | (X["hour"] <= 5)).astype(int)

        return X


class DynamicFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Generic feature engineering that works with any dataset.
    Uses dataset configuration to determine what features to create.
    """

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.column_types = None

    def fit(self, X, y=None):
        analyzer = DatasetAnalyzer(self.config)
        self.column_types = analyzer.analyze_dataframe(X)
        return self

    def transform(self, X):
        X = X.copy()
        return X


def create_dynamic_feature_pipeline(config: DatasetConfig, df: pd.DataFrame) -> Pipeline:
    """
    Create a dynamic feature engineering pipeline based on dataset analysis.

    Args:
        config: Dataset configuration
        df: Sample dataframe for analysis

    Returns:
        Pipeline that can transform any compatible dataframe
    """
    steps = []

    if config.datetime_features_enabled:
        analyzer = DatasetAnalyzer(config)
        datetime_col = analyzer.get_datetime_column(df)

        if datetime_col:
            steps.append(
                ("temporal_features", DynamicTemporalFeatureExtractor(datetime_column=datetime_col))
            )

    steps.append(("feature_engineer", DynamicFeatureEngineer(config)))

    return Pipeline(steps)


def create_dynamic_preprocessing_pipeline(
    config: DatasetConfig, column_types: dict[str, list[str]]
) -> ColumnTransformer:
    """
    Create a preprocessing pipeline based on detected column types.

    Args:
        config: Dataset configuration
        column_types: Dictionary of column types from DatasetAnalyzer

    Returns:
        ColumnTransformer for preprocessing
    """
    transformers = []

    numeric_cols = column_types.get("numeric", [])
    categorical_cols = column_types.get("categorical", [])

    temporal_features = [
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "is_peak_morning",
        "is_peak_evening",
        "is_peak_hour",
        "is_night",
    ]

    temporal_numeric = [col for col in temporal_features if col in numeric_cols]
    base_numeric = [col for col in numeric_cols if col not in temporal_features]

    if base_numeric:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy=config.missing_value_strategy)),
                (
                    "scaler",
                    StandardScaler()
                    if config.numeric_strategy == "standard_scaler"
                    else "passthrough",
                ),
            ]
        )
        transformers.append(("num", numeric_pipeline, base_numeric))

    if temporal_numeric:
        transformers.append(("temporal", "passthrough", temporal_numeric))

    if categorical_cols:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    if config.categorical_strategy == "one_hot_encoder"
                    else "passthrough",
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    if not transformers:
        raise ValueError(
            "No valid feature transformers could be created. Check your dataset configuration."
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_features_dynamic(df: pd.DataFrame, config: DatasetConfig):
    """
    Dynamic version of prepare_features that works with any dataset.

    Args:
        df: Input dataframe
        config: Dataset configuration

    Returns:
        Tuple of (features_df, target_series, column_types)
    """
    feature_pipeline = create_dynamic_feature_pipeline(config, df)
    df_features = feature_pipeline.fit_transform(df)

    analyzer = DatasetAnalyzer(config)
    column_types = analyzer.analyze_dataframe(df_features)

    temporal_features = [
        "hour",
        "day_of_week",
        "day_of_month",
        "month",
        "is_weekend",
        "is_peak_morning",
        "is_peak_evening",
        "is_peak_hour",
        "is_night",
    ]

    for tf in temporal_features:
        if tf in df_features.columns and tf not in column_types["numeric"]:
            column_types["numeric"].append(tf)

    all_feature_cols = column_types["numeric"] + column_types["categorical"]

    available_features = [col for col in all_feature_cols if col in df_features.columns]

    X = df_features[available_features]
    y = df_features[config.target_column]

    return X, y, column_types
