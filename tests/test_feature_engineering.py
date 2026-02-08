import numpy as np
import pandas as pd
import pytest

from src.models.feature_engineering import (
    TemporalFeatureExtractor,
    TimeSeriesFeatureEngineer,
    create_preprocessing_pipeline,
    get_feature_columns,
    prepare_features,
)


@pytest.fixture
def sample_df():
    """72 hours of hourly air quality readings"""
    np.random.seed(42)
    n = 72
    dates = pd.date_range("2004-03-10 00:00:00", periods=n, freq="h")
    return pd.DataFrame(
        {
            "datetime": dates,
            "CO(GT)": np.random.uniform(0.5, 5.0, n),
            "PT08.S1(CO)": np.random.uniform(600, 2000, n),
            "NMHC(GT)": np.random.uniform(10, 300, n),
            "C6H6(GT)": np.random.uniform(1.0, 40.0, n),
            "PT08.S2(NMHC)": np.random.uniform(600, 1600, n),
            "NOx(GT)": np.random.uniform(50, 500, n),
            "PT08.S3(NOx)": np.random.uniform(300, 1500, n),
            "NO2(GT)": np.random.uniform(30, 250, n),
            "PT08.S4(NO2)": np.random.uniform(700, 2000, n),
            "PT08.S5(O3)": np.random.uniform(500, 2500, n),
            "T": np.random.uniform(5, 35, n),
            "RH": np.random.uniform(20, 80, n),
            "AH": np.random.uniform(0.3, 1.5, n),
        }
    )


class TestTemporalFeatureExtractor:
    def test_extracts_hour(self, sample_df):
        extractor = TemporalFeatureExtractor()
        result = extractor.fit_transform(sample_df)
        assert "hour" in result.columns
        assert result["hour"].min() >= 0
        assert result["hour"].max() <= 23

    def test_extracts_day_of_week(self, sample_df):
        extractor = TemporalFeatureExtractor()
        result = extractor.fit_transform(sample_df)
        assert "day_of_week" in result.columns

    def test_extracts_is_weekend(self, sample_df):
        extractor = TemporalFeatureExtractor()
        result = extractor.fit_transform(sample_df)
        assert "is_weekend" in result.columns
        assert set(result["is_weekend"].unique()).issubset({0, 1})

    def test_extracts_is_night(self, sample_df):
        extractor = TemporalFeatureExtractor()
        result = extractor.fit_transform(sample_df)
        assert "is_night" in result.columns


class TestTimeSeriesFeatureEngineer:
    def test_creates_lag_features(self, sample_df):
        extractor = TemporalFeatureExtractor()
        df = extractor.fit_transform(sample_df)
        engineer = TimeSeriesFeatureEngineer()
        result = engineer.fit_transform(df)
        assert "CO(GT)_lag_1" in result.columns
        assert "CO(GT)_lag_3" in result.columns
        assert "CO(GT)_lag_6" in result.columns

    def test_creates_rolling_mean(self, sample_df):
        extractor = TemporalFeatureExtractor()
        df = extractor.fit_transform(sample_df)
        engineer = TimeSeriesFeatureEngineer()
        result = engineer.fit_transform(df)
        assert "CO(GT)_roll_mean_6" in result.columns
        assert "CO(GT)_roll_mean_24" in result.columns

    def test_creates_rolling_std(self, sample_df):
        extractor = TemporalFeatureExtractor()
        df = extractor.fit_transform(sample_df)
        engineer = TimeSeriesFeatureEngineer()
        result = engineer.fit_transform(df)
        assert "CO(GT)_roll_std_6" in result.columns

    def test_creates_rate_of_change(self, sample_df):
        extractor = TemporalFeatureExtractor()
        df = extractor.fit_transform(sample_df)
        engineer = TimeSeriesFeatureEngineer()
        result = engineer.fit_transform(df)
        assert "CO(GT)_roc" in result.columns

    def test_drops_rows_with_nan_from_lagging(self, sample_df):
        extractor = TemporalFeatureExtractor()
        df = extractor.fit_transform(sample_df)
        engineer = TimeSeriesFeatureEngineer()
        result = engineer.fit_transform(df)
        feature_cols = get_feature_columns()
        all_cols = feature_cols["numeric"] + feature_cols["binary"]
        available = [c for c in all_cols if c in result.columns]
        assert result[available].isna().sum().sum() == 0


class TestFullPipeline:
    def test_prepare_features_returns_X_and_y(self, sample_df):
        X, y = prepare_features(sample_df, target_col="C6H6(GT)")
        assert len(X) > 0
        assert len(y) > 0
        assert "C6H6(GT)" not in X.columns

    def test_preprocessing_pipeline_fits(self, sample_df):
        X, y = prepare_features(sample_df, target_col="C6H6(GT)")
        preprocessor = create_preprocessing_pipeline()
        X_transformed = preprocessor.fit_transform(X)
        assert X_transformed.shape[0] == len(X)
        assert X_transformed.shape[1] > 0
