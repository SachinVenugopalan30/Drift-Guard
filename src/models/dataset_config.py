from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class DatasetConfig:
    """
    Configuration for dataset-agnostic model training.
    Defines how to handle features, target, and preprocessing for any dataset.
    """

    target_column: str
    exclude_columns: list[str] = field(default_factory=list)

    datetime_columns: list[str] | None = None
    numeric_columns: list[str] | None = None
    categorical_columns: list[str] | None = None

    auto_detect_types: bool = True
    datetime_features_enabled: bool = True

    numeric_strategy: str = "standard_scaler"
    categorical_strategy: str = "one_hot_encoder"
    missing_value_strategy: str = "median"

    max_categorical_cardinality: int = 50
    min_numeric_unique_ratio: float = 0.05

    @classmethod
    def from_dict(cls, config: dict) -> "DatasetConfig":
        """Create DatasetConfig from dictionary (e.g., from YAML)"""
        dataset_cfg = config.get("dataset", {})
        preprocessing_cfg = config.get("preprocessing", {})

        return cls(
            target_column=config.get("data", {}).get("target_column", "target"),
            exclude_columns=config.get("data", {}).get("drop_columns", []),
            datetime_columns=dataset_cfg.get("datetime_columns"),
            numeric_columns=dataset_cfg.get("numeric_columns"),
            categorical_columns=dataset_cfg.get("categorical_columns"),
            auto_detect_types=dataset_cfg.get("auto_detect_types", True),
            datetime_features_enabled=dataset_cfg.get("datetime_features_enabled", True),
            numeric_strategy=preprocessing_cfg.get("numeric_features", {}).get(
                "strategy", "standard_scaler"
            ),
            categorical_strategy=preprocessing_cfg.get("categorical_features", {}).get(
                "strategy", "one_hot_encoder"
            ),
            missing_value_strategy=preprocessing_cfg.get("missing_values", {}).get(
                "strategy", "median"
            ),
            max_categorical_cardinality=dataset_cfg.get("max_categorical_cardinality", 50),
            min_numeric_unique_ratio=dataset_cfg.get("min_numeric_unique_ratio", 0.05),
        )


class DatasetAnalyzer:
    """
    Automatically analyzes datasets and determines column types.
    Makes the system work with any dataset without hardcoded feature definitions.
    """

    def __init__(self, config: DatasetConfig):
        self.config = config

    def analyze_dataframe(self, df: pd.DataFrame) -> dict[str, list[str]]:
        """
        Analyze dataframe and categorize columns into types.

        Returns:
            Dictionary with keys: 'numeric', 'categorical', 'datetime', 'excluded'
        """
        result = {
            "numeric": [],
            "categorical": [],
            "datetime": [],
            "excluded": [],
        }

        exclude_set = set(self.config.exclude_columns + [self.config.target_column])

        for col in df.columns:
            if col in exclude_set:
                result["excluded"].append(col)
                continue

            if self.config.auto_detect_types:
                col_type = self._detect_column_type(df[col])
            else:
                col_type = self._get_specified_type(col)

            if col_type:
                result[col_type].append(col)

        return result

    def _detect_column_type(self, series: pd.Series) -> str | None:
        """
        Automatically detect column type based on data characteristics.
        """
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        if pd.api.types.is_object_dtype(series):
            try:
                pd.to_datetime(series.dropna().iloc[:100], errors="raise")
                return "datetime"
            except (ValueError, TypeError):
                pass

        if pd.api.types.is_numeric_dtype(series):
            unique_ratio = series.nunique() / len(series)

            if unique_ratio < self.config.min_numeric_unique_ratio:
                return "categorical"

            if series.nunique() < self.config.max_categorical_cardinality and series.dtype in [
                "int64",
                "int32",
            ]:
                return "categorical"

            return "numeric"

        if pd.api.types.is_categorical_dtype(series) or pd.api.types.is_object_dtype(series):
            if series.nunique() <= self.config.max_categorical_cardinality:
                return "categorical"
            else:
                return None

        return None

    def _get_specified_type(self, col: str) -> str | None:
        """Get column type from user-specified configuration"""
        if self.config.datetime_columns and col in self.config.datetime_columns:
            return "datetime"
        if self.config.numeric_columns and col in self.config.numeric_columns:
            return "numeric"
        if self.config.categorical_columns and col in self.config.categorical_columns:
            return "categorical"
        return None

    def get_datetime_column(self, df: pd.DataFrame) -> str | None:
        """
        Find the primary datetime column for temporal feature extraction.
        Prioritizes user-specified datetime columns, then auto-detects.
        """
        if self.config.datetime_columns:
            for col in self.config.datetime_columns:
                if col in df.columns:
                    return col

        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col

            if pd.api.types.is_object_dtype(df[col]):
                try:
                    pd.to_datetime(df[col].dropna().iloc[:100], errors="raise")
                    return col
                except (ValueError, TypeError):
                    continue

        return None


class DatasetValidator:
    """
    Validates that a dataset meets minimum requirements for training.
    """

    @staticmethod
    def validate_dataset(df: pd.DataFrame, config: DatasetConfig) -> dict[str, Any]:
        """
        Validate dataset and return validation results.

        Returns:
            Dict with 'valid' (bool), 'errors' (list), 'warnings' (list)
        """
        errors = []
        warnings = []

        if config.target_column not in df.columns:
            errors.append(f"Target column '{config.target_column}' not found in dataset")
        elif df[config.target_column].isna().all():
            errors.append(f"Target column '{config.target_column}' contains only missing values")

        if len(df) < 100:
            warnings.append(
                f"Dataset has only {len(df)} rows. Recommend at least 1000 for reliable training"
            )

        if df.duplicated().sum() > len(df) * 0.1:
            warnings.append(
                f"Dataset has {df.duplicated().sum()} duplicate rows ({df.duplicated().sum() / len(df) * 100:.1f}%)"
            )

        missing_pct = df.isna().sum() / len(df)
        high_missing_cols = missing_pct[missing_pct > 0.5].index.tolist()
        if high_missing_cols:
            warnings.append(f"Columns with >50% missing values: {high_missing_cols}")

        analyzer = DatasetAnalyzer(config)
        column_types = analyzer.analyze_dataframe(df)

        total_features = len(column_types["numeric"]) + len(column_types["categorical"])
        if total_features == 0:
            errors.append(
                "No valid features detected. Check column types and exclude_columns configuration"
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "column_types": column_types,
            "total_features": total_features,
            "n_numeric": len(column_types["numeric"]),
            "n_categorical": len(column_types["categorical"]),
            "n_datetime": len(column_types["datetime"]),
        }

    @staticmethod
    def print_validation_report(validation_result: dict):
        """Print a formatted validation report"""
        print("\n" + "=" * 80)
        print("DATASET VALIDATION REPORT")
        print("=" * 80)

        if validation_result["valid"]:
            print("\n✓ Dataset validation PASSED")
        else:
            print("\n✗ Dataset validation FAILED")

        if validation_result["errors"]:
            print("\nErrors:")
            for error in validation_result["errors"]:
                print(f"  ✗ {error}")

        if validation_result["warnings"]:
            print("\nWarnings:")
            for warning in validation_result["warnings"]:
                print(f"  ⚠ {warning}")

        print("\nDetected Features:")
        print(f"  Numeric features: {validation_result['n_numeric']}")
        print(f"  Categorical features: {validation_result['n_categorical']}")
        print(f"  Datetime features: {validation_result['n_datetime']}")
        print(f"  Total features: {validation_result['total_features']}")

        if "column_types" in validation_result:
            types = validation_result["column_types"]
            if types["numeric"]:
                print(f"\n  Numeric columns: {', '.join(types['numeric'][:10])}")
                if len(types["numeric"]) > 10:
                    print(f"    ... and {len(types['numeric']) - 10} more")

            if types["categorical"]:
                print(f"\n  Categorical columns: {', '.join(types['categorical'][:10])}")
                if len(types["categorical"]) > 10:
                    print(f"    ... and {len(types['categorical']) - 10} more")

        print("\n" + "=" * 80)
