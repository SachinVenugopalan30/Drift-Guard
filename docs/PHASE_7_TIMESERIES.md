# Phase 7: Time-Series Data Support

## Overview

Extend DriftGuard to handle time-series forecasting tasks with specialized features for temporal dependencies, seasonality detection, and sequence-based drift monitoring.

## Objectives

1. Support time-series forecasting models (ARIMA, Prophet, LSTM)
2. Detect temporal drift patterns (concept drift over time windows)
3. Handle sequential data preprocessing and feature engineering
4. Implement rolling window validation for time-series
5. Add seasonality and trend decomposition
6. Create time-series specific visualizations

## Technical Challenges

### Time-Series Specifics
- **Temporal Order**: Cannot shuffle data during train/test split
- **Autocorrelation**: Features depend on previous timesteps
- **Seasonality**: Patterns repeat over time (daily, weekly, yearly)
- **Non-Stationarity**: Statistical properties change over time
- **Concept Drift**: Target relationship changes gradually

## Implementation Plan

### 7.1 Time-Series Configuration

**New Dataset Type: `timeseries`**

```yaml
dataset:
  type: "timeseries"  # vs "tabular"

  # Time-series specific settings
  timeseries:
    timestamp_column: "datetime"
    frequency: "H"  # Hourly, D=Daily, W=Weekly, etc.

    # Sequence configuration
    sequence_length: 168  # 7 days of hourly data
    forecast_horizon: 24  # Predict next 24 hours
    stride: 1  # Step between sequences

    # Stationarity tests
    test_stationarity: true
    make_stationary: true  # Auto-differencing if needed

    # Seasonality detection
    detect_seasonality: true
    seasonal_periods: [24, 168]  # Hourly, weekly
```

### 7.2 Time-Series Feature Engineering

**Auto-Generated Temporal Features:**
- Lag features (t-1, t-2, ..., t-n)
- Rolling statistics (mean, std, min, max over windows)
- Exponential moving averages (EMA)
- Time since event features
- Cyclical encoding (hour, day_of_week as sin/cos)

**Example:**
```python
class TimeSeriesFeatureEngineer:
    def create_lag_features(self, df, target_col, lags=[1, 2, 7, 14]):
        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        return df

    def create_rolling_features(self, df, target_col, windows=[7, 14, 30]):
        for window in windows:
            df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window).mean()
            df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window).std()
        return df

    def create_cyclical_features(self, df, timestamp_col):
        df['hour_sin'] = np.sin(2 * np.pi * df[timestamp_col].dt.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df[timestamp_col].dt.hour / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df[timestamp_col].dt.dayofweek / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df[timestamp_col].dt.dayofweek / 7)
        return df
```

### 7.3 Time-Series Validation

**Rolling Window Cross-Validation:**

```python
class TimeSeriesValidator:
    def rolling_window_split(self, df, n_splits=5, test_size=0.2):
        """
        Create time-based train/test splits maintaining temporal order.

        Example with 1000 samples, 5 splits:
        Split 1: Train[0:600], Test[600:700]
        Split 2: Train[0:700], Test[700:800]
        Split 3: Train[0:800], Test[800:900]
        Split 4: Train[0:900], Test[900:1000]
        """
        total_size = len(df)
        test_samples = int(total_size * test_size)

        splits = []
        for i in range(n_splits):
            test_end = total_size - (n_splits - i - 1) * test_samples
            test_start = test_end - test_samples
            train_end = test_start

            train_idx = df.index[:train_end]
            test_idx = df.index[test_start:test_end]

            splits.append((train_idx, test_idx))

        return splits
```

### 7.4 Time-Series Drift Detection

**Temporal Distribution Drift:**

```python
class TemporalDriftDetector:
    def detect_temporal_drift(self, baseline_window, current_window):
        """
        Compare statistical properties of time windows.

        Checks:
        - Mean shift (sudden level change)
        - Variance change (volatility shift)
        - Trend change (slope difference)
        - Seasonality disruption
        """
        results = {
            'mean_shift': self._test_mean_shift(baseline_window, current_window),
            'variance_change': self._test_variance_change(baseline_window, current_window),
            'trend_change': self._test_trend_change(baseline_window, current_window),
            'seasonality_disruption': self._test_seasonality(baseline_window, current_window),
        }

        return results

    def detect_concept_drift(self, model, historical_performance):
        """
        Detect gradual performance degradation over time.
        Uses CUSUM or Page-Hinkley test.
        """
        # Calculate cumulative sum of performance deviations
        deviations = historical_performance - historical_performance.mean()
        cusum = np.cumsum(deviations)

        drift_detected = np.abs(cusum).max() > self.threshold
        drift_point = np.abs(cusum).argmax() if drift_detected else None

        return {
            'drift_detected': drift_detected,
            'drift_point': drift_point,
            'cusum_values': cusum
        }
```

### 7.5 Model Support

**Supported Algorithms:**

1. **Statistical Models**
   - ARIMA / SARIMA (statsmodels)
   - Exponential Smoothing
   - Prophet (Facebook)

2. **ML Models**
   - Random Forest with lag features
   - Gradient Boosting (XGBoost, LightGBM)
   - Linear models with engineered features

3. **Deep Learning** (Future)
   - LSTM / GRU
   - Temporal Convolutional Networks
   - Transformers (Temporal Fusion Transformer)

**Configuration Example:**

```yaml
model:
  algorithm: "Prophet"  # or "ARIMA", "RandomForestTimeSeries"

  params:
    # Prophet-specific
    seasonality_mode: "multiplicative"
    yearly_seasonality: true
    weekly_seasonality: true
    daily_seasonality: false

    # Or ARIMA
    # order: [1, 1, 1]  # (p, d, q)
    # seasonal_order: [1, 1, 1, 24]  # (P, D, Q, s)
```

### 7.6 Time-Series Visualizations

**Frontend Dashboard Additions:**

1. **Forecast vs Actual Plot**
   - Line chart showing predictions vs ground truth
   - Confidence intervals (shaded area)
   - Residuals subplot

2. **Autocorrelation Function (ACF/PACF)**
   - Identify lag dependencies
   - Validate model assumptions

3. **Seasonal Decomposition**
   - Trend component
   - Seasonal component
   - Residual component

4. **Rolling Performance Metrics**
   - MAPE/MAE over time windows
   - Detect performance degradation periods

5. **Drift Timeline**
   - Vertical markers showing drift detection points
   - Annotated with drift type (mean shift, variance, etc.)

### 7.7 Example Use Cases

#### Energy Consumption Forecasting

```yaml
dataset:
  type: "timeseries"
  timeseries:
    timestamp_column: "timestamp"
    frequency: "H"
    sequence_length: 168  # 1 week
    forecast_horizon: 24  # 1 day ahead

data:
  target_column: "energy_kwh"
  baseline_path: "data/energy_baseline.parquet"

model:
  algorithm: "Prophet"
  params:
    seasonality_mode: "multiplicative"
    weekly_seasonality: true
    daily_seasonality: true
```

#### Stock Price Prediction

```yaml
dataset:
  type: "timeseries"
  timeseries:
    timestamp_column: "date"
    frequency: "D"
    sequence_length: 60  # 60 days
    forecast_horizon: 1  # Next day
    make_stationary: true

data:
  target_column: "close_price"

model:
  algorithm: "RandomForestTimeSeries"
  params:
    n_estimators: 200
    # Auto-generates lag features
```

#### Demand Forecasting

```yaml
dataset:
  type: "timeseries"
  timeseries:
    timestamp_column: "week"
    frequency: "W"
    sequence_length: 52  # 1 year
    forecast_horizon: 4  # 4 weeks ahead
    seasonal_periods: [52]  # Yearly

data:
  target_column: "demand"

model:
  algorithm: "SARIMA"
  params:
    order: [1, 1, 1]
    seasonal_order: [1, 1, 1, 52]
```

## Testing Requirements

### 7.1 Time-Series Validation Tests
- Test rolling window split maintains temporal order
- Verify no data leakage (future → past)
- Validate forecast horizon configuration

### 7.2 Feature Engineering Tests
- Test lag feature generation
- Verify rolling statistics calculations
- Test cyclical encoding (sin/cos for time features)

### 7.3 Drift Detection Tests
- Test mean shift detection
- Test variance change detection
- Test concept drift detection (CUSUM/Page-Hinkley)
- Validate seasonality disruption detection

### 7.4 Model Integration Tests
- Test Prophet model training and forecasting
- Test ARIMA model with seasonal components
- Test ML models with time-series features

### 7.5 End-to-End Tests
- Train model on time-series data
- Detect temporal drift
- Trigger retraining
- Validate improved forecast

## Implementation Checklist

- [ ] Create time-series dataset configuration schema
- [ ] Implement time-series feature engineering
- [ ] Add lag and rolling feature generators
- [ ] Implement cyclical encoding for temporal features
- [ ] Create rolling window validation
- [ ] Add temporal drift detection (mean shift, variance, trend)
- [ ] Implement concept drift detection (CUSUM)
- [ ] Add Prophet model support
- [ ] Add ARIMA/SARIMA model support
- [ ] Create time-series specific visualizations
- [ ] Add forecast vs actual plots to dashboard
- [ ] Implement seasonal decomposition viz
- [ ] Add ACF/PACF plots
- [ ] Create rolling performance metric charts
- [ ] Write comprehensive time-series tests
- [ ] Document time-series usage examples
- [ ] Create time-series configuration templates

## Benefits

1. **Specialized Support**: Purpose-built for temporal data
2. **Temporal Drift Detection**: Catches distribution shifts over time
3. **Better Features**: Auto-generated lag, rolling, seasonal features
4. **Proper Validation**: No data leakage with rolling windows
5. **Multiple Models**: Support for statistical and ML approaches
6. **Production Ready**: Drift monitoring works with time-series patterns

## Next Steps After Phase 7

- **Phase 8**: Multi-model ensembling and A/B testing
- **Phase 9**: Real-time streaming data support
- **Phase 10**: Automated hyperparameter tuning pipeline

