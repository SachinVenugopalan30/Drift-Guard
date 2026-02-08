import numpy as np
import pandas as pd
import pytest

from src.models.dataset_config import DatasetAnalyzer, DatasetConfig, DatasetValidator
from src.models.feature_engineering_dynamic import (
    DynamicTemporalFeatureExtractor,
    prepare_features_dynamic,
)


class TestDatasetConfig:
    """Tests for DatasetConfig and dataset analysis"""

    def test_dataset_config_from_dict(self):
        """Test creating DatasetConfig from dictionary"""
        config_dict = {
            "data": {"target_column": "price", "drop_columns": ["id", "name"]},
            "dataset": {
                "auto_detect_types": True,
                "datetime_features_enabled": True,
                "max_categorical_cardinality": 50,
            },
            "preprocessing": {
                "numeric_features": {"strategy": "standard_scaler"},
                "categorical_features": {"strategy": "one_hot_encoder"},
                "missing_values": {"strategy": "median"},
            },
        }

        config = DatasetConfig.from_dict(config_dict)

        assert config.target_column == "price"
        assert config.exclude_columns == ["id", "name"]
        assert config.auto_detect_types is True
        assert config.max_categorical_cardinality == 50

    def test_dataset_analyzer_numeric_detection(self):
        """Test automatic detection of numeric columns"""
        df = pd.DataFrame(
            {
                "id": range(100),
                "price": np.random.uniform(10, 100, 100),
                "quantity": np.random.randint(1, 200, 100),
                "category": np.random.choice(["A", "B", "C"], 100),
                "target": np.random.uniform(100, 500, 100),
            }
        )

        config = DatasetConfig(
            target_column="target", exclude_columns=["id"], min_numeric_unique_ratio=0.01
        )
        analyzer = DatasetAnalyzer(config)

        column_types = analyzer.analyze_dataframe(df)

        assert "price" in column_types["numeric"]
        assert "quantity" in column_types["numeric"]
        assert "category" in column_types["categorical"]
        assert "target" in column_types["excluded"]
        assert "id" in column_types["excluded"]

    def test_dataset_analyzer_categorical_detection(self):
        """Test detection of categorical columns with low cardinality"""
        df = pd.DataFrame(
            {
                "status": ["active", "inactive", "active", "pending"] * 25,
                "region": ["north", "south", "east", "west"] * 25,
                "high_cardinality_id": range(100),
                "target": np.random.rand(100),
            }
        )

        config = DatasetConfig(target_column="target", max_categorical_cardinality=10)
        analyzer = DatasetAnalyzer(config)

        column_types = analyzer.analyze_dataframe(df)

        assert "status" in column_types["categorical"]
        assert "region" in column_types["categorical"]
        assert "high_cardinality_id" in column_types["numeric"]

    def test_dataset_analyzer_datetime_detection(self):
        """Test automatic detection of datetime columns"""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=100, freq="h"),
                "date_string": ["2024-01-01", "2024-01-02"] * 50,
                "value": np.random.rand(100),
                "target": np.random.rand(100),
            }
        )

        config = DatasetConfig(target_column="target")
        analyzer = DatasetAnalyzer(config)

        column_types = analyzer.analyze_dataframe(df)

        assert "timestamp" in column_types["datetime"]

    def test_dataset_analyzer_get_datetime_column(self):
        """Test finding primary datetime column"""
        df = pd.DataFrame(
            {
                "created_at": pd.date_range("2024-01-01", periods=100, freq="h"),
                "value": np.random.rand(100),
                "target": np.random.rand(100),
            }
        )

        config = DatasetConfig(target_column="target")
        analyzer = DatasetAnalyzer(config)

        datetime_col = analyzer.get_datetime_column(df)

        assert datetime_col == "created_at"


class TestDatasetValidator:
    """Tests for dataset validation"""

    def test_validator_valid_dataset(self):
        """Test validation passes for valid dataset"""
        df = pd.DataFrame(
            {
                "feature1": np.random.rand(1000),
                "feature2": np.random.rand(1000),
                "category": np.random.choice(["A", "B", "C"], 1000),
                "target": np.random.rand(1000),
            }
        )

        config = DatasetConfig(target_column="target")
        result = DatasetValidator.validate_dataset(df, config)

        assert result["valid"] is True
        assert len(result["errors"]) == 0
        assert result["total_features"] > 0

    def test_validator_missing_target(self):
        """Test validation fails when target column is missing"""
        df = pd.DataFrame({"feature1": [1, 2, 3], "feature2": [4, 5, 6]})

        config = DatasetConfig(target_column="nonexistent_target")
        result = DatasetValidator.validate_dataset(df, config)

        assert result["valid"] is False
        assert any("Target column" in error for error in result["errors"])

    def test_validator_small_dataset_warning(self):
        """Test validation warns about small datasets"""
        df = pd.DataFrame({"feature1": [1, 2, 3], "target": [10, 20, 30]})

        config = DatasetConfig(target_column="target")
        result = DatasetValidator.validate_dataset(df, config)

        assert any("rows" in warning.lower() for warning in result["warnings"])

    def test_validator_high_missing_values_warning(self):
        """Test validation warns about high missing values"""
        df = pd.DataFrame(
            {
                "feature1": [1, 2, None, None, None] * 200,
                "feature2": [1, 2, 3, 4, 5] * 200,
                "target": [10, 20, 30, 40, 50] * 200,
            }
        )

        config = DatasetConfig(target_column="target")
        result = DatasetValidator.validate_dataset(df, config)

        assert any("missing" in warning.lower() for warning in result["warnings"])


class TestDynamicFeatureEngineering:
    """Tests for dynamic feature engineering"""

    def test_temporal_feature_extraction(self):
        """Test temporal feature extraction from datetime column"""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=100, freq="h"),
                "value": np.random.rand(100),
            }
        )

        extractor = DynamicTemporalFeatureExtractor(datetime_column="timestamp")
        extractor.fit(df)
        result = extractor.transform(df)

        assert "hour" in result.columns
        assert "day_of_week" in result.columns
        assert "month" in result.columns
        assert "is_weekend" in result.columns
        assert "is_peak_hour" in result.columns

    def test_temporal_feature_extraction_auto_detect(self):
        """Test automatic datetime column detection"""
        df = pd.DataFrame(
            {
                "created_at": pd.date_range("2024-01-01", periods=100, freq="h"),
                "value": np.random.rand(100),
            }
        )

        extractor = DynamicTemporalFeatureExtractor()
        extractor.fit(df)
        result = extractor.transform(df)

        assert "hour" in result.columns
        assert extractor.detected_datetime_column == "created_at"

    def test_prepare_features_dynamic_basic(self):
        """Test complete dynamic feature preparation"""
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=500, freq="h"),
                "numeric1": np.random.rand(500),
                "numeric2": np.random.randint(1, 100, 500),
                "category1": np.random.choice(["A", "B", "C"], 500),
                "category2": np.random.choice(["X", "Y"], 500),
                "target": np.random.rand(500) * 100,
            }
        )

        config = DatasetConfig(
            target_column="target", datetime_features_enabled=True, auto_detect_types=True
        )

        X, y, column_types = prepare_features_dynamic(df, config)

        assert X.shape[0] == 500
        assert y.shape[0] == 500
        assert len(column_types["numeric"]) > 0
        assert len(column_types["categorical"]) > 0

    def test_prepare_features_dynamic_no_datetime(self):
        """Test feature preparation without datetime column"""
        df = pd.DataFrame(
            {
                "numeric1": np.random.rand(500),
                "numeric2": np.random.randint(1, 100, 500),
                "category": np.random.choice(["A", "B", "C"], 500),
                "target": np.random.rand(500) * 100,
            }
        )

        config = DatasetConfig(
            target_column="target", datetime_features_enabled=False, auto_detect_types=True
        )

        X, y, column_types = prepare_features_dynamic(df, config)

        assert X.shape[0] == 500
        assert "numeric1" in column_types["numeric"]
        assert "category" in column_types["categorical"]

    def test_prepare_features_dynamic_with_exclusions(self):
        """Test feature preparation with excluded columns"""
        df = pd.DataFrame(
            {
                "id": range(500),
                "user_id": [f"user_{i}" for i in range(500)],
                "feature1": np.random.rand(500),
                "feature2": np.random.rand(500),
                "target": np.random.rand(500) * 100,
            }
        )

        config = DatasetConfig(
            target_column="target", exclude_columns=["id", "user_id"], auto_detect_types=True
        )

        X, y, column_types = prepare_features_dynamic(df, config)

        assert "id" not in X.columns
        assert "user_id" not in X.columns
        assert "id" in column_types["excluded"]
        assert "user_id" in column_types["excluded"]


class TestDynamicTrainingIntegration:
    """Integration tests for dynamic training pipeline"""

    @pytest.fixture
    def sample_ecommerce_data(self, tmp_path):
        """Create sample e-commerce dataset"""
        n_samples = 1000

        df = pd.DataFrame(
            {
                "order_date": pd.date_range("2024-01-01", periods=n_samples, freq="h"),
                "num_items": np.random.randint(1, 100, n_samples),
                "discount_amount": np.random.uniform(0, 50, n_samples),
                "product_category": np.random.choice(
                    ["Electronics", "Clothing", "Home", "Books"], n_samples
                ),
                "payment_method": np.random.choice(["Credit", "Debit", "PayPal"], n_samples),
                "customer_segment": np.random.choice(["New", "Returning", "VIP"], n_samples),
                "order_total": np.random.uniform(10, 500, n_samples),
            }
        )

        data_path = tmp_path / "ecommerce_data.parquet"
        df.to_parquet(data_path)

        return str(data_path)

    def test_dynamic_training_with_ecommerce_data(self, sample_ecommerce_data):
        """Test that dynamic training works with e-commerce dataset"""
        config = DatasetConfig(
            target_column="order_total",
            exclude_columns=[],
            auto_detect_types=True,
            datetime_features_enabled=True,
        )

        df = pd.read_parquet(sample_ecommerce_data)

        validation_result = DatasetValidator.validate_dataset(df, config)
        assert validation_result["valid"] is True

        X, y, column_types = prepare_features_dynamic(df, config)

        assert X.shape[0] == len(df)
        assert y.shape[0] == len(df)
        assert "num_items" in column_types["numeric"]
        assert "product_category" in column_types["categorical"]
        assert len(column_types["numeric"]) > 0
