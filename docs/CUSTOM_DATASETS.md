# Using DriftGuard with Custom Datasets

DriftGuard is designed to work with any regression dataset, not just NYC Taxi data. This guide explains how to adapt DriftGuard to your own data.

## Quick Start

To use DriftGuard with your dataset, you need to:
1. Prepare your data in Parquet or CSV format
2. Create a configuration file
3. Train a model using dynamic mode
4. Set up drift monitoring

## Dataset Requirements

### Minimum Requirements
- **Format**: Parquet (recommended) or CSV
- **Target Variable**: One numeric column for regression
- **Features**: At least one feature column (numeric or categorical)
- **Samples**: Recommended minimum 1,000 rows
- **Missing Values**: Handled automatically (configurable strategy)

### Supported Column Types
- **Numeric**: Continuous or discrete numerical values
- **Categorical**: Low-cardinality categorical features (<50 unique values by default)
- **Datetime**: Timestamps for temporal feature extraction

## Configuration

### Basic Configuration Template

```yaml
model:
  name: "my-model"
  algorithm: "RandomForestRegressor"  # or "LinearRegression"
  params:
    n_estimators: 100
    max_depth: 10
    random_state: 42
    n_jobs: -1

data:
  baseline_path: "data/my_dataset.parquet"
  validation_split: 0.2
  random_state: 42
  target_column: "my_target"  # REQUIRED: Your target variable
  drop_columns: []  # Columns to exclude (IDs, etc.)

dataset:
  auto_detect_types: true  # Automatically detect feature types
  datetime_features_enabled: true  # Extract temporal features
  max_categorical_cardinality: 50  # Max unique values for categorical
  min_numeric_unique_ratio: 0.05   # Min unique ratio for numeric

preprocessing:
  numeric_features:
    strategy: "standard_scaler"  # or "min_max_scaler", "robust_scaler"
  categorical_features:
    strategy: "one_hot_encoder"
    handle_unknown: "ignore"
  missing_values:
    strategy: "median"  # or "mean", "most_frequent"

mlflow:
  experiment_name: "my-experiment"
  run_name: "baseline-run"
  tags:
    domain: "my_domain"
  metrics:
    - "rmse"
    - "mae"
    - "r2_score"
```

### Configuration Options Explained

#### `dataset.auto_detect_types`
When `true`, DriftGuard automatically determines which columns are numeric, categorical, or datetime based on their characteristics.

**Auto-Detection Logic:**
- **Numeric**: Columns with dtype float/int AND unique ratio > `min_numeric_unique_ratio`
- **Categorical**: String columns OR low-cardinality numeric (<`max_categorical_cardinality` unique values)
- **Datetime**: Columns with datetime dtype OR parseable date strings

#### `dataset.max_categorical_cardinality`
Maximum number of unique values for a column to be treated as categorical. Columns exceeding this limit are excluded to avoid sparse encoding.

**Recommended values:**
- Small datasets (<10K rows): 20-30
- Medium datasets (10K-100K): 50-100
- Large datasets (>100K): 100-200

#### `dataset.min_numeric_unique_ratio`
Minimum ratio of unique values to total rows for a numeric column. Columns below this ratio may be treated as categorical.

**Examples:**
- `0.05` (5%): A column with 50 unique values in 1,000 rows = numeric
- `0.01` (1%): More lenient, treats more columns as numeric

### Manual Column Specification

If auto-detection doesn't work well for your data, you can manually specify column types:

```yaml
dataset:
  auto_detect_types: false  # Disable auto-detection

  # Explicitly specify column types
  datetime_columns:
    - "timestamp"
    - "created_at"

  numeric_columns:
    - "price"
    - "quantity"
    - "distance"

  categorical_columns:
    - "category"
    - "region"
    - "status"
```

## Training with Custom Datasets

### Step 1: Prepare Your Data

```python
import pandas as pd

# Load your data
df = pd.read_csv("my_data.csv")

# Save as Parquet (recommended for performance)
df.to_parquet("data/baseline/my_dataset.parquet")
```

### Step 2: Validate Your Dataset

```python
from src.models.dataset_config import DatasetConfig, DatasetValidator

# Create configuration
config = DatasetConfig(
    target_column="my_target",
    exclude_columns=["id", "customer_id"],
    auto_detect_types=True
)

# Validate dataset
validation_result = DatasetValidator.validate_dataset(df, config)
DatasetValidator.print_validation_report(validation_result)
```

**Sample Output:**
```
================================================================================
DATASET VALIDATION REPORT
================================================================================

✓ Dataset validation PASSED

Detected Features:
  Numeric features: 12
  Categorical features: 4
  Datetime features: 1
  Total features: 17

  Numeric columns: price, quantity, discount, shipping_cost, ...
  Categorical columns: category, region, payment_method, ...
```

### Step 3: Train Your Model

```bash
# Using dynamic training (recommended for custom datasets)
python src/models/train_dynamic.py \
  --config config/my_config.yaml \
  --data data/baseline/my_dataset.parquet
```

**Or programmatically:**
```python
from src.models.train_dynamic import train_model_dynamic

run_id, metrics = train_model_dynamic(
    config_path="config/my_config.yaml",
    data_path="data/baseline/my_dataset.parquet"
)

print(f"Model trained! RMSE: {metrics['rmse']:.4f}")
```

## Example Use Cases

### E-Commerce: Order Value Prediction

**Dataset Structure:**
```
order_date, num_items, discount_amount, product_category, payment_method, order_total
```

**Configuration:** See `config/examples/ecommerce_example.yaml`

**Key Settings:**
```yaml
target_column: "order_total"
drop_columns: ["order_id", "customer_id", "customer_email"]
datetime_columns: ["order_date"]
categorical_columns: ["product_category", "payment_method", "customer_segment"]
```

### IoT/Sensor Data: Energy Prediction

**Dataset Structure:**
```
timestamp, temperature, humidity, pressure, device_type, energy_consumption
```

**Configuration:** See `config/examples/sensor_data_example.yaml`

**Key Settings:**
```yaml
target_column: "energy_consumption"
drop_columns: ["device_id", "location_id"]
datetime_columns: ["timestamp"]
preprocessing:
  numeric_features:
    strategy: "robust_scaler"  # Better for sensor data with outliers
  missing_values:
    strategy: "median"  # Robust to sensor failures
```

## Common Issues and Solutions

### Issue: Too Many Features After One-Hot Encoding

**Problem:** High-cardinality categorical columns create thousands of features.

**Solution:**
```yaml
dataset:
  max_categorical_cardinality: 30  # Reduce threshold

  # Or manually exclude high-cardinality columns
data:
  drop_columns: ["product_id", "user_id"]  # Unique identifiers
```

### Issue: Integer Columns Treated as Categorical

**Problem:** Columns like "year" (2020, 2021, 2022) detected as categorical.

**Solution:**
```yaml
dataset:
  min_numeric_unique_ratio: 0.01  # Lower threshold

  # Or manually specify
  numeric_columns: ["year", "month", "quantity"]
```

### Issue: Date Strings Not Detected

**Problem:** Date columns in string format not automatically detected.

**Solution:**
```yaml
dataset:
  datetime_columns: ["date_column"]  # Manually specify

# Or preprocess before training
```
```python
df["date_column"] = pd.to_datetime(df["date_column"])
```

### Issue: Missing Values Causing Errors

**Problem:** High percentage of missing values in key features.

**Solutions:**
1. **Impute missing values:**
```yaml
preprocessing:
  missing_values:
    strategy: "median"  # or "mean", "most_frequent"
```

2. **Drop columns with excessive missing values:**
```yaml
data:
  drop_columns: ["column_with_90_percent_missing"]
```

3. **Drop rows with missing target:**
```python
df = df.dropna(subset=["target_column"])
```

## Testing Your Configuration

### Quick Validation Script

```python
from src.models.dataset_config import DatasetConfig, DatasetValidator
from src.models.feature_engineering_dynamic import prepare_features_dynamic
import pandas as pd
import yaml

# Load config
with open("config/my_config.yaml") as f:
    config_dict = yaml.safe_load(f)

# Load data
df = pd.read_parquet(config_dict["data"]["baseline_path"])

# Create dataset config
dataset_config = DatasetConfig.from_dict(config_dict)

# Validate
validation_result = DatasetValidator.validate_dataset(df, dataset_config)
DatasetValidator.print_validation_report(validation_result)

if validation_result["valid"]:
    # Test feature engineering
    X, y, column_types = prepare_features_dynamic(df, dataset_config)
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)}")
else:
    print("\nFix validation errors before training!")
```

## Drift Monitoring with Custom Datasets

Once your model is trained, drift monitoring works the same way:

```python
from src.monitoring.drift_detector import DriftDetector
import pandas as pd

# Load baseline and production data
baseline_df = pd.read_parquet("data/baseline/my_dataset.parquet")
production_df = pd.read_parquet("data/production/current_logs.parquet")

# Initialize drift detector
detector = DriftDetector(
    baseline_data=baseline_df,
    drift_threshold=0.3,  # 30% of features must drift
    stattest="ks"  # Kolmogorov-Smirnov test
)

# Detect drift
drift_results = detector.detect_drift(production_df)

if drift_results["drift_detected"]:
    print("⚠ Drift detected! Triggering retraining...")
    # Trigger CI/CD pipeline
```

## Best Practices

1. **Start with Auto-Detection**: Use `auto_detect_types: true` initially, then refine manually if needed.

2. **Validate First**: Always run dataset validation before training to catch issues early.

3. **Exclude Identifiers**: Drop ID columns, user IDs, and other unique identifiers.

4. **Handle Time Features**: Use temporal feature extraction for datetime columns instead of raw timestamps.

5. **Monitor Feature Distribution**: Check feature distributions match between baseline and production data.

6. **Version Your Configs**: Store configurations in Git alongside code for reproducibility.

7. **Test with Small Samples**: Validate your configuration on a small subset first (e.g., 1,000 rows).

## Need Help?

- Check example configurations in `config/examples/`
- Review test cases in `tests/test_dynamic_datasets.py`
- See `CLAUDE.md` for project architecture details
