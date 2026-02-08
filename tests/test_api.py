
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
