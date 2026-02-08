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
