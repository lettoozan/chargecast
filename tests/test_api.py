import pytest
from fastapi.testclient import TestClient

from chargecast.api import app

VALID = {"station_type": "city", "hour": 18, "day_of_week": 2, "month": 1, "temperature": 3.0}


@pytest.fixture()
def client(trained_model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained_model_path))
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.csv"))
    # 'with' runs the lifespan handler, so the model is loaded like in production
    with TestClient(app) as c:
        yield c


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ChargeCast" in response.text


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_kwh(client, tmp_path):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert response.json()["expected_kwh"] >= 0
    assert (tmp_path / "predictions.csv").exists()  # request was logged for drift checks


@pytest.mark.parametrize(
    "bad", [{"hour": 25}, {"station_type": "airport"}, {"month": 0}, {"temperature": 99}]
)
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json={**VALID, **bad}).status_code == 422


def test_metrics_endpoint(client):
    client.post("/predict", json=VALID)
    body = client.get("/metrics/").text
    assert "prediction_requests_total" in body
