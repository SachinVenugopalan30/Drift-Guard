from datetime import datetime as dt

from pydantic import BaseModel, Field


class AirQualityFeatures(BaseModel):
    """Input features for air quality benzene prediction"""

    datetime: dt = Field(..., description="Timestamp of reading")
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
    timestamp: dt = Field(default_factory=dt.utcnow, description="Prediction timestamp")
    count: int = Field(..., description="Number of predictions")


class ForecastRequest(BaseModel):
    """Request model for forecasting"""

    horizon_days: int = Field(..., ge=1, le=90, description="Forecast horizon in days")
    base_reading: AirQualityFeatures | None = Field(
        default=None,
        description="Optional base reading to anchor the forecast",
    )
    use_latest_log: bool = Field(
        default=True,
        description="Use latest production log if base_reading is not provided",
    )


class ForecastPoint(BaseModel):
    timestamp: dt = Field(..., description="Forecast timestamp")
    prediction: float = Field(..., description="Forecasted benzene concentration (ug/m3)")
    method: str = Field(..., description="Forecasting method used")


class ForecastResponse(BaseModel):
    """Response model for forecasts"""

    forecasts: list[ForecastPoint]
    model_version: str
    request_id: str
    timestamp: dt = Field(default_factory=dt.utcnow)
    count: int
    drift_checked: bool = True
    drift_detected: bool | None = None
    drift_share: float | None = None


class ModelInfo(BaseModel):
    """Model information response"""

    model_name: str
    model_version: str | None
    model_uri: str | None
    status: str
