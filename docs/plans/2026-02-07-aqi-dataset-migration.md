# UCI Air Quality Dataset Migration & Frontend Rewrite

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the NYC taxi fare dataset with the UCI Air Quality dataset (Benzene prediction), rewrite feature engineering for time series, update all downstream consumers (API, monitoring, scripts, tests), and rewrite the frontend dashboard with a distinctive air-quality-themed aesthetic.

**Architecture:** The data loader becomes an `AirQualityDataLoader` that reads the UCI CSV (semicolon-delimited, comma-decimal European format). Feature engineering shifts from taxi-specific transformers to time series transformers (temporal, lag, rolling stats, rate of change). The API schema changes from `TripFeatures` to `AirQualityFeatures`. The frontend gets a complete visual overhaul themed around atmospheric/environmental monitoring. All downstream code (drift monitoring, CI/CD trigger, scripts, tests) is updated to reference the new feature names.

**Tech Stack:** Python, pandas, scikit-learn, FastAPI, Pydantic, Next.js 14, React 18, TypeScript, Tailwind CSS, Recharts

---

## UCI Air Quality Dataset Reference

- **Source:** UCI Machine Learning Repository - Air Quality dataset
- **Format:** CSV, semicolon-delimited, European decimal (comma instead of period)
- **Rows:** ~9,358 hourly observations (March 2004 - February 2005)
- **Target:** `C6H6(GT)` - Benzene concentration (ug/m3)
- **Key columns:**
  - `Date`, `Time` - timestamp fields
  - `CO(GT)` - Carbon monoxide (mg/m3)
  - `PT08.S1(CO)` - Tin oxide sensor for CO
  - `NMHC(GT)` - Non-methanic hydrocarbons (ug/m3)
  - `C6H6(GT)` - Benzene (TARGET)
  - `PT08.S2(NMHC)` - Titania sensor for NMHC
  - `NOx(GT)` - Nitrogen oxides (ppb)
  - `PT08.S3(NOx)` - Tungsten oxide sensor for NOx
  - `NO2(GT)` - Nitrogen dioxide (ug/m3)
  - `PT08.S4(NO2)` - Tungsten oxide sensor for NO2
  - `PT08.S5(O3)` - Indium oxide sensor for O3
  - `T` - Temperature (C)
  - `RH` - Relative humidity (%)
  - `AH` - Absolute humidity
- **Missing values:** Coded as -200

---

## Task 1: Download and commit the UCI Air Quality dataset

**Files:**
- Create: `data/baseline/AirQualityUCI.csv`
- Create: `scripts/download_dataset.py`

**Step 1: Create download script**

Write `scripts/download_dataset.py`:

```python
import argparse
from pathlib import Path
from urllib.request import urlretrieve
import zipfile
import os


def download_uci_air_quality(output_dir: str = "data/baseline"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    zip_path = output_path / "AirQualityUCI.zip"
    csv_path = output_path / "AirQualityUCI.csv"

    if csv_path.exists():
        print(f"Dataset already exists at {csv_path}")
        return str(csv_path)

    url = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
    print(f"Downloading from {url}...")
    urlretrieve(url, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(output_path)

    zip_path.unlink()
    print(f"Dataset saved to {csv_path}")
    return str(csv_path)


def main():
    parser = argparse.ArgumentParser(description="Download UCI Air Quality dataset")
    parser.add_argument("--output-dir", type=str, default="data/baseline")
    args = parser.parse_args()
    download_uci_air_quality(args.output_dir)


if __name__ == "__main__":
    main()
```

**Step 2: Run the download script**

Run: `python scripts/download_dataset.py`
Expected: CSV file appears at `data/baseline/AirQualityUCI.csv`

**Step 3: Verify the file downloaded correctly**

Run: `head -5 data/baseline/AirQualityUCI.csv`
Expected: Semicolon-delimited rows with European decimal format (commas in numbers)

**Step 4: Commit**

```bash
git add scripts/download_dataset.py
git commit -m "feat: add UCI Air Quality dataset download script"
```

Note: Do NOT commit the CSV to git -- it should be managed by DVC or .gitignore.

---

## Task 2: Rewrite `data_loader.py` - Replace TaxiDataLoader with AirQualityDataLoader

**Files:**
- Modify: `src/models/data_loader.py` (full rewrite)

**Step 1: Write the failing test**

Create `tests/test_data_loader.py`:

```python
import pandas as pd
import pytest
from pathlib import Path

from src.models.data_loader import AirQualityDataLoader


@pytest.fixture
def sample_csv(tmp_path):
    csv_content = (
        "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);"
        "NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
        "10/03/2004;18.00.00;2,6;1360;150;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;\n"
        "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;\n"
        "10/03/2004;20.00.00;2,2;1402;88;9,0;939;131;1140;114;1555;1074;11,9;54,0;0,7502;;\n"
        "10/03/2004;21.00.00;2,2;1376;80;9,2;948;172;1092;122;1584;1203;11,0;60,0;0,7867;;\n"
        "10/03/2004;22.00.00;1,6;1272;51;6,5;836;131;1205;116;1490;1110;11,2;59,6;0,7888;;\n"
    )
    csv_file = tmp_path / "AirQualityUCI.csv"
    csv_file.write_text(csv_content)
    return str(csv_file)


def test_load_csv(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert len(df) == 5
    assert "datetime" in df.columns
    assert "C6H6(GT)" in df.columns


def test_european_decimal_parsing(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert df["CO(GT)"].iloc[0] == pytest.approx(2.6)
    assert df["T"].iloc[0] == pytest.approx(13.6)


def test_missing_values_handled(sample_csv, tmp_path):
    csv_content = (
        "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);"
        "NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
        "10/03/2004;18.00.00;-200;1360;-200;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;\n"
        "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;\n"
    )
    csv_file = tmp_path / "missing.csv"
    csv_file.write_text(csv_content)
    loader = AirQualityDataLoader(str(csv_file))
    df = loader.load()
    assert df["CO(GT)"].isna().sum() == 1
    assert df["NMHC(GT)"].isna().sum() == 1


def test_datetime_column_created(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert pd.api.types.is_datetime64_any_dtype(df["datetime"])


def test_validate_removes_rows_with_missing_target(sample_csv, tmp_path):
    csv_content = (
        "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);"
        "NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;\n"
        "10/03/2004;18.00.00;2,6;1360;150;-200;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;\n"
        "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;\n"
    )
    csv_file = tmp_path / "bad_target.csv"
    csv_file.write_text(csv_content)
    loader = AirQualityDataLoader(str(csv_file))
    df = loader.load()
    df = loader.validate(df)
    assert len(df) == 1
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_loader.py -v`
Expected: FAIL - `AirQualityDataLoader` does not exist yet

**Step 3: Write the implementation**

Rewrite `src/models/data_loader.py`:

```python
from pathlib import Path
from typing import Optional

import pandas as pd


SENSOR_COLUMNS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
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

TARGET_COLUMN = "C6H6(GT)"


class AirQualityDataLoader:
    """
    Loads and cleans the UCI Air Quality dataset.
    Handles the European CSV format (semicolon-delimited, comma decimals)
    and replaces -200 sentinel values with NaN.
    """

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.file_path,
            sep=";",
            decimal=",",
            na_values=["", " "],
            low_memory=False,
        )

        # Drop unnamed trailing columns from the CSV format
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        # Drop rows where Date is missing (empty trailing rows)
        df = df.dropna(subset=["Date"])

        # Combine Date and Time into a single datetime column
        df["datetime"] = pd.to_datetime(
            df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S"
        )
        df = df.drop(columns=["Date", "Time"])

        # Replace -200 sentinel values with NaN across all sensor columns
        for col in SENSOR_COLUMNS:
            if col in df.columns:
                df[col] = df[col].replace(-200, pd.NA).astype("Float64")

        return df.sort_values("datetime").reset_index(drop=True)

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        initial_count = len(df)

        # Remove rows where the target is missing
        df = df.dropna(subset=[TARGET_COLUMN])

        # Remove rows with negative sensor values (invalid readings)
        for col in SENSOR_COLUMNS:
            if col in df.columns and col != TARGET_COLUMN:
                df = df[df[col].isna() | (df[col] >= 0)]

        removed = initial_count - len(df)
        if removed > 0:
            print(
                f"Validation removed {removed:,} invalid records "
                f"({removed / initial_count * 100:.2f}%)"
            )

        return df.reset_index(drop=True)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_data_loader.py -v`
Expected: All 5 tests PASS

**Step 5: Commit**

```bash
git add src/models/data_loader.py tests/test_data_loader.py
git commit -m "feat: replace TaxiDataLoader with AirQualityDataLoader"
```

---

## Task 3: Rewrite `feature_engineering.py` - Time series features

**Files:**
- Modify: `src/models/feature_engineering.py` (full rewrite)

**Step 1: Write the failing test**

Create `tests/test_feature_engineering.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.models.feature_engineering import (
    TemporalFeatureExtractor,
    TimeSeriesFeatureEngineer,
    create_feature_pipeline,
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_feature_engineering.py -v`
Expected: FAIL - old classes exist but new ones (`TimeSeriesFeatureEngineer`) do not

**Step 3: Write the implementation**

Rewrite `src/models/feature_engineering.py`:

```python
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

        for sensor in LAG_SENSORS:
            if sensor not in X.columns:
                continue

            # Lag features
            for lag in LAG_PERIODS:
                X[f"{sensor}_lag_{lag}"] = X[sensor].shift(lag)

            # Rolling mean and std
            for window in ROLLING_WINDOWS:
                X[f"{sensor}_roll_mean_{window}"] = (
                    X[sensor].rolling(window=window, min_periods=window).mean()
                )
                X[f"{sensor}_roll_std_{window}"] = (
                    X[sensor].rolling(window=window, min_periods=window).std()
                )

            # Rate of change (difference from previous reading)
            X[f"{sensor}_roc"] = X[sensor].diff()

        # Drop rows that have NaN from lag/rolling operations
        lag_and_rolling_cols = [c for c in X.columns if "_lag_" in c or "_roll_" in c or "_roc" in c]
        X = X.dropna(subset=lag_and_rolling_cols).reset_index(drop=True)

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
    # Base sensor readings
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

    # Temporal numeric features
    temporal_numeric = ["hour", "day_of_week", "day_of_month", "month"]

    # Lag features
    lag_features = [
        f"{sensor}_lag_{lag}" for sensor in LAG_SENSORS for lag in LAG_PERIODS
    ]

    # Rolling features
    rolling_features = []
    for sensor in LAG_SENSORS:
        for window in ROLLING_WINDOWS:
            rolling_features.append(f"{sensor}_roll_mean_{window}")
            rolling_features.append(f"{sensor}_roll_std_{window}")

    # Rate of change features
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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_feature_engineering.py -v`
Expected: All tests PASS

**Step 5: Commit**

```bash
git add src/models/feature_engineering.py tests/test_feature_engineering.py
git commit -m "feat: rewrite feature engineering for air quality time series"
```

---

## Task 4: Rewrite `prepare_baseline_data.py`

**Files:**
- Modify: `scripts/prepare_baseline_data.py` (full rewrite)

**Step 1: Rewrite the script**

```python
import argparse
from pathlib import Path

from src.models.data_loader import AirQualityDataLoader


def main():
    parser = argparse.ArgumentParser(description="Prepare baseline dataset from UCI Air Quality CSV")
    parser.add_argument("--input", type=str, default="data/baseline/AirQualityUCI.csv", help="Input CSV path")
    parser.add_argument("--output", type=str, default="data/baseline/processed_baseline.parquet", help="Output file")
    parser.add_argument("--sample-frac", type=float, default=None, help="Sample fraction for testing")
    args = parser.parse_args()

    print("=" * 80)
    print("PREPARING BASELINE DATASET")
    print("=" * 80)

    loader = AirQualityDataLoader(args.input)
    print(f"\nLoading data from {args.input}")
    df = loader.load()
    print(f"Total records loaded: {len(df):,}")
    print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")

    print("\nValidating and cleaning data...")
    df = loader.validate(df)
    print(f"Records after validation: {len(df):,}")

    if args.sample_frac is not None and 0 < args.sample_frac < 1:
        df = df.sample(frac=args.sample_frac, random_state=42)
        print(f"Sampled to {len(df):,} records")

    print("\nDataset statistics:")
    print(df[["CO(GT)", "C6H6(GT)", "NOx(GT)", "T", "RH"]].describe())

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {output_path}...")
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)
    print(f"Saved {len(df):,} records ({output_path.stat().st_size / 1024:.1f} KB)")

    print("\n" + "=" * 80)
    print("BASELINE DATASET PREPARATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
```

**Step 2: Run to verify it works**

Run: `python scripts/prepare_baseline_data.py`
Expected: Parquet file created at `data/baseline/processed_baseline.parquet`

**Step 3: Commit**

```bash
git add scripts/prepare_baseline_data.py
git commit -m "feat: rewrite baseline data preparation for air quality dataset"
```

---

## Task 5: Update `train.py` - Change target column and print formatting

**Files:**
- Modify: `src/models/train.py`

**Step 1: Update train.py**

Changes needed:
1. Remove import of `TaxiDataLoader` (not used, but verify)
2. The `prepare_features` call already uses `config["data"]["target_column"]` which will be updated in config
3. Update the print statements that format metrics as dollars (`$`) -- these should just print raw numbers for Benzene concentration
4. Remove any taxi-specific references

Specific edits in `train.py`:
- Line with `print(f"\nValidation RMSE: ${val_metrics['rmse']:.2f}")` -- remove the `$` signs
- Same for MAE line

```python
# Change these lines (near bottom of train_model function):
# FROM:
print(f"\nValidation RMSE: ${val_metrics['rmse']:.2f}")
print(f"Validation MAE: ${val_metrics['mae']:.2f}")
# TO:
print(f"\nValidation RMSE: {val_metrics['rmse']:.4f}")
print(f"Validation MAE: {val_metrics['mae']:.4f}")
```

**Step 2: Verify training works end-to-end**

Run: `python -m src.models.train --config config/baseline.yaml`
Expected: Training completes, logs to MLflow, prints Benzene metrics

**Step 3: Commit**

```bash
git add src/models/train.py
git commit -m "fix: remove dollar formatting from metrics output"
```

---

## Task 6: Update `config/baseline.yaml`

**Files:**
- Modify: `config/baseline.yaml`

**Step 1: Update the config**

```yaml
# Baseline Model Training Configuration

model:
  name: "baseline-model"
  type: "random_forest"
  algorithm: "RandomForestRegressor"

  params:
    n_estimators: 100
    max_depth: 10
    min_samples_split: 5
    min_samples_leaf: 2
    random_state: 42
    n_jobs: -1

data:
  baseline_path: "data/baseline/processed_baseline.parquet"
  validation_split: 0.2
  random_state: 42
  target_column: "C6H6(GT)"
  feature_columns: null
  drop_columns: []

preprocessing:
  numeric_features:
    strategy: "standard_scaler"
  missing_values:
    strategy: "median"

mlflow:
  experiment_name: "driftguard-training"
  run_name: "baseline-run-v1"
  tags:
    phase: "baseline"
    model_type: "random_forest"
    dataset: "uci-air-quality"
  metrics:
    - "rmse"
    - "mae"
    - "r2_score"
    - "mape"

training:
  cross_validation:
    enabled: true
    n_folds: 5
  early_stopping:
    enabled: false
```

**Step 2: Commit**

```bash
git add config/baseline.yaml
git commit -m "feat: update baseline config for air quality dataset"
```

---

## Task 7: Rewrite API schemas

**Files:**
- Modify: `src/api/schemas.py`

**Step 1: Write the failing test**

Add to `tests/test_api.py` (or create a new `tests/test_schemas.py`):

```python
import pytest
from datetime import datetime
from src.api.schemas import AirQualityFeatures, PredictionRequest


def test_valid_air_quality_features():
    features = AirQualityFeatures(
        datetime="2004-03-10T18:00:00",
        CO_GT=2.6,
        PT08_S1_CO=1360.0,
        NMHC_GT=150.0,
        PT08_S2_NMHC=1046.0,
        NOx_GT=166.0,
        PT08_S3_NOx=1056.0,
        NO2_GT=113.0,
        PT08_S4_NO2=1692.0,
        PT08_S5_O3=1268.0,
        T=13.6,
        RH=48.9,
        AH=0.7578,
    )
    assert features.CO_GT == 2.6


def test_prediction_request_accepts_readings():
    payload = {
        "readings": [
            {
                "datetime": "2004-03-10T18:00:00",
                "CO_GT": 2.6,
                "PT08_S1_CO": 1360.0,
                "NMHC_GT": 150.0,
                "PT08_S2_NMHC": 1046.0,
                "NOx_GT": 166.0,
                "PT08_S3_NOx": 1056.0,
                "NO2_GT": 113.0,
                "PT08_S4_NO2": 1692.0,
                "PT08_S5_O3": 1268.0,
                "T": 13.6,
                "RH": 48.9,
                "AH": 0.7578,
            }
        ]
    }
    request = PredictionRequest(**payload)
    assert len(request.readings) == 1
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py -v`
Expected: FAIL - `AirQualityFeatures` does not exist

**Step 3: Rewrite schemas.py**

```python
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class AirQualityFeatures(BaseModel):
    """Input features for air quality benzene prediction"""

    datetime: datetime = Field(..., description="Timestamp of reading")
    CO_GT: float = Field(..., ge=0, description="CO ground truth (mg/m3)")
    PT08_S1_CO: float = Field(..., ge=0, description="Tin oxide sensor response for CO")
    NMHC_GT: float = Field(default=0.0, ge=0, description="Non-methanic hydrocarbons (ug/m3)")
    PT08_S2_NMHC: float = Field(..., ge=0, description="Titania sensor response for NMHC")
    NOx_GT: float = Field(..., ge=0, description="Nitrogen oxides (ppb)")
    PT08_S3_NOx: float = Field(..., ge=0, description="Tungsten oxide sensor response for NOx")
    NO2_GT: float = Field(..., ge=0, description="Nitrogen dioxide (ug/m3)")
    PT08_S4_NO2: float = Field(..., ge=0, description="Tungsten oxide sensor response for NO2")
    PT08_S5_O3: float = Field(..., ge=0, description="Indium oxide sensor response for O3")
    T: float = Field(..., description="Temperature (Celsius)")
    RH: float = Field(..., ge=0, le=100, description="Relative humidity (%)")
    AH: float = Field(..., ge=0, description="Absolute humidity")


# Map from API field names (underscores) back to dataset column names (with parentheses)
API_TO_DATASET_COLUMNS = {
    "CO_GT": "CO(GT)",
    "PT08_S1_CO": "PT08.S1(CO)",
    "NMHC_GT": "NMHC(GT)",
    "PT08_S2_NMHC": "PT08.S2(NMHC)",
    "NOx_GT": "NOx(GT)",
    "PT08_S3_NOx": "PT08.S3(NOx)",
    "NO2_GT": "NO2(GT)",
    "PT08_S4_NO2": "PT08.S4(NO2)",
    "PT08_S5_O3": "PT08.S5(O3)",
    "T": "T",
    "RH": "RH",
    "AH": "AH",
}


class PredictionRequest(BaseModel):
    """Request model for batch predictions"""

    readings: list[AirQualityFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Response model for predictions"""

    predictions: list[float] = Field(..., description="Predicted benzene concentrations (ug/m3)")
    model_version: str = Field(..., description="Model version used for prediction")
    request_id: str = Field(..., description="Unique request ID for tracking")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Prediction timestamp")
    count: int = Field(..., description="Number of predictions")


class ModelInfo(BaseModel):
    """Model information response"""

    model_name: str
    model_version: Optional[str]
    model_uri: Optional[str]
    status: str
```

**Step 4: Run tests**

Run: `pytest tests/test_schemas.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/api/schemas.py tests/test_schemas.py
git commit -m "feat: replace TripFeatures with AirQualityFeatures schema"
```

---

## Task 8: Update API prediction route

**Files:**
- Modify: `src/api/routes/prediction.py`

**Step 1: Update the prediction route**

```python
import uuid
from datetime import datetime

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from src.api.logger import ProductionLogger
from src.api.schemas import (
    API_TO_DATASET_COLUMNS,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
)
from src.models.feature_engineering import create_feature_pipeline, get_feature_columns

router = APIRouter()
production_logger = ProductionLogger()


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, api_request: Request):
    """
    Make benzene concentration predictions from air quality sensor readings.
    """
    try:
        model_manager = api_request.app.state.model_manager
        request_id = str(uuid.uuid4())
        timestamp = datetime.utcnow()

        readings_data = [reading.model_dump() for reading in request.readings]
        df = pd.DataFrame(readings_data)

        # Rename API field names to dataset column names
        df = df.rename(columns=API_TO_DATASET_COLUMNS)

        feature_pipeline = create_feature_pipeline()
        df_features = feature_pipeline.fit_transform(df)

        feature_cols = get_feature_columns()
        all_features = feature_cols["numeric"] + feature_cols["binary"]
        available = [c for c in all_features if c in df_features.columns]
        X = df_features[available]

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


@router.get("/model/info", response_model=ModelInfo)
async def get_model_info(request: Request):
    try:
        model_manager = request.app.state.model_manager
        info = model_manager.get_model_info()
        return ModelInfo(**info, status="loaded")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")
```

**Step 2: Commit**

```bash
git add src/api/routes/prediction.py
git commit -m "feat: update prediction route for air quality readings"
```

---

## Task 9: Update `src/api/logger.py` - Remove taxi datetime handling

**Files:**
- Modify: `src/api/logger.py`

**Step 1: Update the logger**

In `log_predictions`, remove the taxi-specific `pickup_datetime` conversion block. Replace with generic datetime serialization:

```python
# In log_predictions method, replace the pickup_datetime block with:
feature_copy = feature_dict.copy()
if "datetime" in feature_copy and isinstance(
    feature_copy["datetime"], datetime
):
    feature_copy["datetime"] = feature_copy["datetime"].isoformat()
```

**Step 2: Commit**

```bash
git add src/api/logger.py
git commit -m "fix: update production logger for air quality datetime field"
```

---

## Task 10: Update `src/monitoring/data_extractor.py` - Remove taxi feature engineering

**Files:**
- Modify: `src/monitoring/data_extractor.py`

**Step 1: Rewrite `_parse_logs_to_dataframe`**

The current method has hardcoded taxi feature engineering (peak hours, avg_speed, tolls, etc.). Replace with generic parsing that renames API columns back to dataset columns and applies the standard feature pipeline:

```python
def _parse_logs_to_dataframe(self, rows: list[tuple]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()

    records = []
    for features_json, prediction, timestamp, model_version in rows:
        feature_dict = (
            json.loads(features_json)
            if isinstance(features_json, str)
            else features_json
        )

        if "datetime" in feature_dict:
            feature_dict["datetime"] = pd.to_datetime(feature_dict["datetime"])

        feature_dict["prediction"] = prediction
        feature_dict["log_timestamp"] = timestamp
        feature_dict["model_version"] = model_version

        records.append(feature_dict)

    df = pd.DataFrame(records)

    # Rename API field names back to dataset column names
    from src.api.schemas import API_TO_DATASET_COLUMNS
    df = df.rename(columns=API_TO_DATASET_COLUMNS)

    return df
```

Remove the entire block that does taxi-specific feature engineering (pickup_datetime extraction, avg_speed_mph, total_fees, has_toll, has_tip).

**Step 2: Commit**

```bash
git add src/monitoring/data_extractor.py
git commit -m "feat: simplify data extractor, remove taxi-specific feature engineering"
```

---

## Task 11: Update `src/monitoring/cicd_trigger.py` - Update critical features

**Files:**
- Modify: `src/monitoring/cicd_trigger.py`

**Step 1: Update the critical features list**

In `should_trigger_retraining`, change:

```python
# FROM:
critical_features = ["trip_distance", "trip_duration", "fare_amount"]
# TO:
critical_features = ["CO(GT)", "NOx(GT)", "T"]
```

**Step 2: Commit**

```bash
git add src/monitoring/cicd_trigger.py
git commit -m "feat: update critical features list for air quality"
```

---

## Task 12: Update `scripts/simulate_drift.py`

**Files:**
- Modify: `scripts/simulate_drift.py` (full rewrite)

**Step 1: Rewrite the script**

```python
import argparse
import time
from datetime import datetime, timedelta

import numpy as np
import requests

API_URL = "http://localhost:8000/api/v1/predict"


def generate_normal_readings(n: int = 50, seed: int = 42) -> list[dict]:
    """Generate normal air quality readings (similar to baseline)"""
    np.random.seed(seed)
    base_time = datetime.now() - timedelta(hours=n)

    readings = []
    for i in range(n):
        reading = {
            "datetime": (base_time + timedelta(hours=i)).isoformat(),
            "CO_GT": float(np.random.uniform(0.5, 5.0)),
            "PT08_S1_CO": float(np.random.uniform(600, 2000)),
            "NMHC_GT": float(np.random.uniform(10, 300)),
            "PT08_S2_NMHC": float(np.random.uniform(600, 1600)),
            "NOx_GT": float(np.random.uniform(50, 500)),
            "PT08_S3_NOx": float(np.random.uniform(300, 1500)),
            "NO2_GT": float(np.random.uniform(30, 250)),
            "PT08_S4_NO2": float(np.random.uniform(700, 2000)),
            "PT08_S5_O3": float(np.random.uniform(500, 2500)),
            "T": float(np.random.uniform(5, 35)),
            "RH": float(np.random.uniform(20, 80)),
            "AH": float(np.random.uniform(0.3, 1.5)),
        }
        readings.append(reading)

    return readings


def generate_drifted_readings(
    n: int = 50, drift_factor: float = 2.0, seed: int = 43
) -> list[dict]:
    """
    Generate drifted air quality readings.
    Simulates a pollution event: elevated CO, NOx, and temperature shift.
    """
    np.random.seed(seed)
    base_time = datetime.now() - timedelta(hours=n)

    readings = []
    for i in range(n):
        reading = {
            "datetime": (base_time + timedelta(hours=i)).isoformat(),
            "CO_GT": float(np.random.uniform(3.0, 10.0) * drift_factor),
            "PT08_S1_CO": float(np.random.uniform(1200, 2500)),
            "NMHC_GT": float(np.random.uniform(100, 600)),
            "PT08_S2_NMHC": float(np.random.uniform(900, 2000)),
            "NOx_GT": float(np.random.uniform(200, 800) * drift_factor),
            "PT08_S3_NOx": float(np.random.uniform(200, 800)),
            "NO2_GT": float(np.random.uniform(100, 400)),
            "PT08_S4_NO2": float(np.random.uniform(1200, 2500)),
            "PT08_S5_O3": float(np.random.uniform(300, 1500)),
            "T": float(np.random.uniform(25, 45)),
            "RH": float(np.random.uniform(10, 40)),
            "AH": float(np.random.uniform(0.5, 2.0)),
        }
        readings.append(reading)

    return readings


def send_predictions(readings: list[dict], batch_size: int = 10):
    total = len(readings)
    successful = 0

    for i in range(0, total, batch_size):
        batch = readings[i : i + batch_size]
        payload = {"readings": batch}

        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            successful += len(batch)
            print(f"  Sent batch {i // batch_size + 1}: {len(batch)} readings (total: {successful}/{total})")
        except Exception as e:
            print(f"  Error sending batch: {e}")

        time.sleep(0.5)

    return successful


def main():
    parser = argparse.ArgumentParser(description="Simulate air quality data and drift")
    parser.add_argument("--normal", type=int, default=100, help="Number of normal readings")
    parser.add_argument("--drifted", type=int, default=100, help="Number of drifted readings")
    parser.add_argument("--drift-factor", type=float, default=2.0, help="Drift multiplication factor")
    parser.add_argument("--batch-size", type=int, default=10, help="API batch size")
    args = parser.parse_args()

    print("=" * 80)
    print("AIR QUALITY DRIFT SIMULATION")
    print("=" * 80)

    print(f"\nGenerating {args.normal} normal readings...")
    normal = generate_normal_readings(n=args.normal)
    print("Sending normal readings to API...")
    normal_sent = send_predictions(normal, batch_size=args.batch_size)
    print(f"Sent {normal_sent}/{args.normal} normal readings")

    print(f"\nGenerating {args.drifted} drifted readings (factor={args.drift_factor})...")
    drifted = generate_drifted_readings(n=args.drifted, drift_factor=args.drift_factor)
    print("Sending drifted readings to API...")
    drifted_sent = send_predictions(drifted, batch_size=args.batch_size)
    print(f"Sent {drifted_sent}/{args.drifted} drifted readings")

    print(f"\n{'=' * 80}")
    print("SIMULATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Total sent: {normal_sent + drifted_sent}")
    print(f"\nRun drift monitoring to detect the drift:")
    print(f"  python scripts/run_drift_monitoring.py --hours 1")


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add scripts/simulate_drift.py
git commit -m "feat: rewrite drift simulation for air quality data"
```

---

## Task 13: Update `scripts/run_drift_monitoring.py`

**Files:**
- Modify: `scripts/run_drift_monitoring.py`

**Step 1: Update the feature column list and remove taxi references**

Changes:
1. Remove `pickup_datetime` reference in print statement
2. Replace the `feature_columns` list with air quality features

```python
# Replace the feature_columns list with:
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
```

Also update the print statement that references `pickup_datetime`:
```python
# FROM:
print(f"Date range: {baseline_df['pickup_datetime'].min()} to {baseline_df['pickup_datetime'].max()}")
# TO:
print(f"Date range: {baseline_df['datetime'].min()} to {baseline_df['datetime'].max()}")
```

**Step 2: Commit**

```bash
git add scripts/run_drift_monitoring.py
git commit -m "feat: update drift monitoring for air quality features"
```

---

## Task 14: Update `scripts/monitor_and_trigger.py`

**Files:**
- Modify: `scripts/monitor_and_trigger.py`

**Step 1: Update the feature list**

Same change as Task 13 -- replace the `feature_columns` list:

```python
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
```

**Step 2: Commit**

```bash
git add scripts/monitor_and_trigger.py
git commit -m "feat: update monitor_and_trigger for air quality features"
```

---

## Task 15: Update `scripts/register_features.py`

**Files:**
- Modify: `scripts/register_features.py`

**Step 1: Rewrite the feature definitions**

```python
from src.feature_store.catalog import FeatureCatalog


def register_all_features():
    catalog = FeatureCatalog()

    feature_definitions = {
        "numeric": [
            ("CO(GT)", "Raw: Carbon monoxide ground truth (mg/m3)"),
            ("PT08.S1(CO)", "Raw: Tin oxide sensor response for CO"),
            ("NMHC(GT)", "Raw: Non-methanic hydrocarbons (ug/m3)"),
            ("PT08.S2(NMHC)", "Raw: Titania sensor response for NMHC"),
            ("NOx(GT)", "Raw: Nitrogen oxides (ppb)"),
            ("PT08.S3(NOx)", "Raw: Tungsten oxide sensor response for NOx"),
            ("NO2(GT)", "Raw: Nitrogen dioxide (ug/m3)"),
            ("PT08.S4(NO2)", "Raw: Tungsten oxide sensor response for NO2"),
            ("PT08.S5(O3)", "Raw: Indium oxide sensor response for O3"),
            ("T", "Raw: Temperature (Celsius)"),
            ("RH", "Raw: Relative humidity (%)"),
            ("AH", "Raw: Absolute humidity"),
            ("hour", "Extracted: Hour from datetime (0-23)"),
            ("day_of_week", "Extracted: Day of week from datetime (0=Monday)"),
            ("day_of_month", "Extracted: Day of month from datetime (1-31)"),
            ("month", "Extracted: Month from datetime (1-12)"),
            ("CO(GT)_lag_1", "Lag: CO reading 1 hour ago"),
            ("CO(GT)_lag_3", "Lag: CO reading 3 hours ago"),
            ("CO(GT)_lag_6", "Lag: CO reading 6 hours ago"),
            ("CO(GT)_roll_mean_6", "Rolling: CO 6-hour mean"),
            ("CO(GT)_roll_mean_24", "Rolling: CO 24-hour mean"),
            ("CO(GT)_roc", "Rate of change: CO difference from previous hour"),
        ],
        "binary": [
            ("is_weekend", "Computed: 1 if day_of_week >= 5, else 0"),
            ("is_night", "Computed: 1 if hour in [22-23, 0-5], else 0"),
        ],
    }

    print("Registering features to catalog...")
    catalog.register_feature_set(feature_definitions)

    print("\nFeature catalog contents:")
    for feature_type in ["numeric", "binary"]:
        features = catalog.list_features(feature_type)
        print(f"\n{feature_type.upper()} ({len(features)} features):")
        for feature in features:
            print(f"  - {feature['feature_name']}: {feature['transformation_logic']}")


if __name__ == "__main__":
    register_all_features()
```

**Step 2: Commit**

```bash
git add scripts/register_features.py
git commit -m "feat: update feature catalog registration for air quality"
```

---

## Task 16: Update `tests/test_api.py`

**Files:**
- Modify: `tests/test_api.py`

**Step 1: Rewrite API tests**

```python
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "environment" in data
    assert "model_registry" in data


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "DriftGuard Inference API"
    assert "documentation" in data


def test_model_info_endpoint():
    response = client.get("/api/v1/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "driftguard-model"
    assert data["status"] == "loaded"
    assert "model_version" in data


def _sample_reading():
    return {
        "datetime": "2004-03-10T18:00:00",
        "CO_GT": 2.6,
        "PT08_S1_CO": 1360.0,
        "NMHC_GT": 150.0,
        "PT08_S2_NMHC": 1046.0,
        "NOx_GT": 166.0,
        "PT08_S3_NOx": 1056.0,
        "NO2_GT": 113.0,
        "PT08_S4_NO2": 1692.0,
        "PT08_S5_O3": 1268.0,
        "T": 13.6,
        "RH": 48.9,
        "AH": 0.7578,
    }


def test_prediction_endpoint_single_reading():
    payload = {"readings": [_sample_reading()]}

    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert isinstance(data["predictions"][0], float)
    assert data["count"] == 1
    assert "model_version" in data
    assert "request_id" in data


def test_prediction_endpoint_batch():
    reading1 = _sample_reading()
    reading2 = _sample_reading()
    reading2["datetime"] = "2004-03-10T19:00:00"
    reading2["CO_GT"] = 3.1
    reading2["T"] = 15.2

    payload = {"readings": [reading1, reading2]}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert len(data["predictions"]) == 2
    assert data["count"] == 2


def test_prediction_endpoint_validation():
    invalid_payload = {
        "readings": [
            {
                "datetime": "2004-03-10T18:00:00",
                "CO_GT": -5.0,
                "PT08_S1_CO": 1360.0,
                "NMHC_GT": 150.0,
                "PT08_S2_NMHC": 1046.0,
                "NOx_GT": 166.0,
                "PT08_S3_NOx": 1056.0,
                "NO2_GT": 113.0,
                "PT08_S4_NO2": 1692.0,
                "PT08_S5_O3": 1268.0,
                "T": 13.6,
                "RH": 48.9,
                "AH": 0.7578,
            }
        ]
    }
    response = client.post("/api/v1/predict", json=invalid_payload)
    assert response.status_code == 422
```

**Step 2: Commit**

```bash
git add tests/test_api.py
git commit -m "feat: rewrite API tests for air quality schema"
```

---

## Task 17: Update `tests/test_ci_pipeline.py`

**Files:**
- Modify: `tests/test_ci_pipeline.py`

**Step 1: Update the synthetic data fixture**

Replace the `training_data_path` fixture to generate air quality data instead of taxi data:

```python
@pytest.fixture(scope="class")
def training_data_path(self, tmp_path_factory):
    import numpy as np

    tmp_dir = tmp_path_factory.mktemp("data")
    data_path = tmp_dir / "test_baseline_data.parquet"

    np.random.seed(42)
    n_samples = 1000

    df = pd.DataFrame(
        {
            "datetime": pd.date_range("2004-03-10", periods=n_samples, freq="h"),
            "CO(GT)": np.random.uniform(0.5, 5.0, n_samples),
            "PT08.S1(CO)": np.random.uniform(600, 2000, n_samples),
            "NMHC(GT)": np.random.uniform(10, 300, n_samples),
            "C6H6(GT)": np.random.uniform(1.0, 40.0, n_samples),
            "PT08.S2(NMHC)": np.random.uniform(600, 1600, n_samples),
            "NOx(GT)": np.random.uniform(50, 500, n_samples),
            "PT08.S3(NOx)": np.random.uniform(300, 1500, n_samples),
            "NO2(GT)": np.random.uniform(30, 250, n_samples),
            "PT08.S4(NO2)": np.random.uniform(700, 2000, n_samples),
            "PT08.S5(O3)": np.random.uniform(500, 2500, n_samples),
            "T": np.random.uniform(5, 35, n_samples),
            "RH": np.random.uniform(20, 80, n_samples),
            "AH": np.random.uniform(0.3, 1.5, n_samples),
        }
    )

    df.to_parquet(data_path)
    return str(data_path)
```

Also update the dollar-sign formatted print statements in assertion messages if any reference fare amounts.

**Step 2: Commit**

```bash
git add tests/test_ci_pipeline.py
git commit -m "feat: update CI pipeline tests for air quality data"
```

---

## Task 18: Frontend rewrite - Setup and theming

From here onward, the tasks cover the full frontend rewrite. The aesthetic should evoke atmospheric/environmental monitoring -- think dark theme inspired by scientific instrument dashboards, with an earthy but modern palette.

**Files:**
- Modify: `frontend/package.json` (add `framer-motion`)
- Modify: `frontend/tailwind.config.js`
- Modify: `frontend/src/app/globals.css`
- Modify: `frontend/src/app/layout.tsx`

**Step 1: Install framer-motion**

Run: `cd frontend && npm install framer-motion`

**Step 2: Update `tailwind.config.js`**

```javascript
/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        surface: {
          50: '#f7f8f8',
          100: '#edeef1',
          200: '#d8dbdf',
          300: '#b5bac3',
          400: '#8c93a1',
          500: '#6d7686',
          600: '#585f6e',
          700: '#484e5a',
          800: '#3d424c',
          900: '#2c3038',
          950: '#1a1d23',
        },
        moss: {
          50: '#f0faf0',
          100: '#dbf2db',
          200: '#b8e5b9',
          300: '#84d087',
          400: '#52b557',
          500: '#2f9935',
          600: '#217c28',
          700: '#1d6223',
          800: '#1b4e1f',
          900: '#18401c',
          950: '#08230b',
        },
        amber: {
          50: '#fffbeb',
          400: '#fbbf24',
          500: '#f59e0b',
          600: '#d97706',
        },
        coral: {
          400: '#f87171',
          500: '#ef4444',
          600: '#dc2626',
        },
      },
      fontFamily: {
        display: ['"DM Sans"', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      animation: {
        'fade-in': 'fadeIn 0.5s ease-out forwards',
        'slide-up': 'slideUp 0.5s ease-out forwards',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(12px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
}
```

**Step 3: Update `globals.css`**

```css
@tailwind base;
@tailwind components;
@tailwind utilities;

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,100..1000;1,9..40,100..1000&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-primary: #1a1d23;
  --bg-secondary: #2c3038;
  --bg-card: #24272e;
  --border-subtle: #3d424c;
  --text-primary: #edeef1;
  --text-secondary: #8c93a1;
  --accent-green: #52b557;
  --accent-amber: #fbbf24;
  --accent-coral: #f87171;
}

body {
  background-color: var(--bg-primary);
  color: var(--text-primary);
  font-family: 'DM Sans', sans-serif;
}

/* Scrollbar styling for the dark theme */
::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}

::-webkit-scrollbar-track {
  background: var(--bg-primary);
}

::-webkit-scrollbar-thumb {
  background: var(--border-subtle);
  border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
  background: var(--text-secondary);
}
```

**Step 4: Update `layout.tsx`**

```tsx
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DriftGuard - Air Quality Monitoring",
  description: "MLOps reliability engine for air quality prediction models",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
```

**Step 5: Commit**

```bash
cd frontend
git add package.json package-lock.json tailwind.config.js src/app/globals.css src/app/layout.tsx
git commit -m "feat: frontend theming - dark atmospheric dashboard"
```

---

## Task 19: Frontend rewrite - Update API client

**Files:**
- Modify: `frontend/src/lib/api.ts`

**Step 1: Update interfaces and API calls**

Update the `DriftAlert` interface and any references to taxi-specific fields. The drift API endpoints remain the same -- only the data shapes change. Key changes:

- `DriftAlert.drifted_features` should reference air quality feature names
- Remove any taxi-specific type definitions
- Update description comments

The actual API endpoints (`/api/v1/drift/alerts`, `/api/v1/drift/latest`, etc.) stay the same. The interfaces just need to be generic enough. The current interfaces are already fairly generic -- just update comments and any hardcoded feature references.

**Step 2: Commit**

```bash
git add src/lib/api.ts
git commit -m "feat: update API client types for air quality domain"
```

---

## Task 20: Frontend rewrite - DriftGauge component

**Files:**
- Modify: `frontend/src/components/DriftGauge.tsx`

**Step 1: Rewrite the gauge with the new theme**

Rewrite using the new color palette (moss green for healthy, amber for warning, coral for critical). Add framer-motion entrance animation. Keep the SVG gauge approach but update colors and typography to use DM Sans / JetBrains Mono.

**Step 2: Commit**

```bash
git add src/components/DriftGauge.tsx
git commit -m "feat: restyle DriftGauge with atmospheric theme"
```

---

## Task 21: Frontend rewrite - DriftHeatmap component

**Files:**
- Modify: `frontend/src/components/DriftHeatmap.tsx`

**Step 1: Rewrite the heatmap**

Update colors: use a green-to-amber-to-coral gradient scale instead of the current green-yellow-red. Update feature labels to reference air quality sensors (CO, NOx, NO2, O3, T, RH). Use JetBrains Mono for the numeric values. Add fade-in animation.

**Step 2: Commit**

```bash
git add src/components/DriftHeatmap.tsx
git commit -m "feat: restyle DriftHeatmap for air quality features"
```

---

## Task 22: Frontend rewrite - ModelMetricsChart component

**Files:**
- Modify: `frontend/src/components/ModelMetricsChart.tsx`

**Step 1: Update the chart**

Update Recharts theme to match dark background (surface-950). Use moss-400 for the line color. Update axis text color to text-secondary. Use JetBrains Mono for axis labels.

**Step 2: Commit**

```bash
git add src/components/ModelMetricsChart.tsx
git commit -m "feat: restyle metrics chart with dark theme"
```

---

## Task 23: Frontend rewrite - Main dashboard page

**Files:**
- Modify: `frontend/src/app/page.tsx`

**Step 1: Full rewrite of page.tsx**

This is the largest frontend change. The dashboard should:

1. **Header**: "DriftGuard" with subtitle "Air Quality Monitoring", system health dot, dark surface-950 background
2. **Top stat cards** (3 columns): Current model version, drift status (% features drifted), last deployment -- styled with surface-900 cards, subtle border, moss/amber/coral accent colors
3. **Main content** (2 columns):
   - Left: DriftGauge + recent drift alerts list (scrollable, latest 5 alerts with sensor names)
   - Right: Model performance metrics grid (RMSE, MAE, R2, MAPE) in small cards, plus traceability info (MLflow run, git commit)
4. **Bottom**: DriftHeatmap spanning full width, showing air quality features over 7 days
5. **Animations**: Staggered fade-in using framer-motion `motion.div` with increasing `animation-delay` on each section
6. **Typography**: DM Sans for headings/body, JetBrains Mono for numeric values and IDs
7. **Remove**: All taxi-specific labels ("fare", "trip", "taxi")
8. **Add**: Air quality context labels ("Benzene prediction", "Sensor readings", "ug/m3")

Use `framer-motion` for the staggered entrance:
```tsx
<motion.div
  initial={{ opacity: 0, y: 12 }}
  animate={{ opacity: 1, y: 0 }}
  transition={{ delay: 0.1 * index }}
>
```

**Step 2: Verify the frontend builds**

Run: `cd frontend && npm run build`
Expected: Build succeeds with no errors

**Step 3: Commit**

```bash
git add src/app/page.tsx
git commit -m "feat: rewrite dashboard for air quality monitoring theme"
```

---

## Task 24: Final integration verification

**Step 1: Run ruff formatting and linting on all Python files**

Run: `ruff format . && ruff check --fix .`
Expected: No errors

**Step 2: Run all Python tests**

Run: `pytest tests/test_data_loader.py tests/test_feature_engineering.py tests/test_schemas.py -v`
Expected: All tests pass

**Step 3: Run frontend build**

Run: `cd frontend && npm run build`
Expected: Build succeeds

**Step 4: Final commit**

```bash
git add -A
git commit -m "chore: final lint and formatting pass"
```

---

## Summary of all files changed

| File | Action |
|------|--------|
| `scripts/download_dataset.py` | Create |
| `tests/test_data_loader.py` | Create |
| `tests/test_feature_engineering.py` | Create |
| `tests/test_schemas.py` | Create |
| `src/models/data_loader.py` | Full rewrite |
| `src/models/feature_engineering.py` | Full rewrite |
| `src/api/schemas.py` | Full rewrite |
| `src/api/routes/prediction.py` | Rewrite |
| `src/api/logger.py` | Minor edit |
| `src/monitoring/data_extractor.py` | Rewrite `_parse_logs_to_dataframe` |
| `src/monitoring/cicd_trigger.py` | Update critical features list |
| `config/baseline.yaml` | Update target, tags |
| `scripts/prepare_baseline_data.py` | Full rewrite |
| `scripts/simulate_drift.py` | Full rewrite |
| `scripts/run_drift_monitoring.py` | Update feature list |
| `scripts/monitor_and_trigger.py` | Update feature list |
| `scripts/register_features.py` | Full rewrite |
| `tests/test_api.py` | Full rewrite |
| `tests/test_ci_pipeline.py` | Update fixture |
| `frontend/package.json` | Add framer-motion |
| `frontend/tailwind.config.js` | New theme |
| `frontend/src/app/globals.css` | Dark theme styles |
| `frontend/src/app/layout.tsx` | Updated metadata |
| `frontend/src/lib/api.ts` | Update types |
| `frontend/src/components/DriftGauge.tsx` | Restyle |
| `frontend/src/components/DriftHeatmap.tsx` | Restyle |
| `frontend/src/components/ModelMetricsChart.tsx` | Restyle |
| `frontend/src/app/page.tsx` | Full rewrite |
