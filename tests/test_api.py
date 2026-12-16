import pytest
from fastapi.testclient import TestClient

from app.main import app

FRAUD_LIKE = {
    "distance_from_home": 250.0,
    "distance_from_last_transaction": 80.0,
    "ratio_to_median_purchase_price": 9.5,
    "repeat_retailer": 0,
    "used_chip": 0,
    "used_pin_number": 0,
    "online_order": 1,
}
LEGIT_LIKE = {
    "distance_from_home": 5.0,
    "distance_from_last_transaction": 0.8,
    "ratio_to_median_purchase_price": 0.7,
    "repeat_retailer": 1,
    "used_chip": 1,
    "used_pin_number": 1,
    "online_order": 0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_fraud(client):
    r = client.post("/predict", json=FRAUD_LIKE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "Fraudulent"
    assert 0 <= body["fraud_probability"] <= 1


def test_predict_legit(client):
    r = client.post("/predict", json=LEGIT_LIKE)
    assert r.status_code == 200
    assert r.json()["prediction"] == "Legitimate"


def test_batch(client):
    r = client.post("/predict/batch", json={"transactions": [FRAUD_LIKE, LEGIT_LIKE]})
    assert r.status_code == 200
    assert [p["prediction"] for p in r.json()] == ["Fraudulent", "Legitimate"]


def test_invalid_input_rejected(client):
    bad = {**LEGIT_LIKE, "used_chip": 5}
    assert client.post("/predict", json=bad).status_code == 422


def test_metrics_exposed(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "fraud_predictions_total" in r.text


def test_customer_lookup_fraud(client):
    r = client.get("/customer/Hamza Sheikh")
    assert r.status_code == 200
    assert r.json()["verdict"] == "FRAUD ALERT"


def test_customer_lookup_safe(client):
    r = client.get("/customer/ali khan")
    assert r.status_code == 200
    assert r.json()["verdict"] == "Safe"


def test_customer_not_found(client):
    assert client.get("/customer/Nobody").status_code == 404
