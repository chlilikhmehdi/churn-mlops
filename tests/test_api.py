
import pytest
from fastapi.testclient import TestClient

from app.main import app, get_model


# ==========================================
# 1. Fixture: remplacer le vrai modèle
# ==========================================

@pytest.fixture
def client(small_model):

    app.dependency_overrides[get_model] = lambda: small_model

    yield TestClient(app)

    app.dependency_overrides.clear()


# ==========================================
# 2. Données de test valides
# ==========================================

VALID = {
    "age": 35,
    "gender": "M",
    "tenure": 12,
    "monthly_charges": 50.0
}


# ==========================================
# 3. Tester une prédiction valide
# ==========================================

def test_predict_valid_input(client):

    r = client.post("/predict", json=VALID)

    assert r.status_code == 200

    body = r.json()

    assert body["churn_prediction"] in (0, 1)

    assert 0.0 <= body["churn_probability"] <= 1.0


# ==========================================
# 4. Tester un type incorrect
# ==========================================

def test_predict_invalid_type(client):

    r = client.post(
        "/predict",
        json={"age": "invalid"}
    )

    assert r.status_code == 422


# ==========================================
# 5. Tester une valeur hors limites
# ==========================================

def test_predict_out_of_range(client):

    r = client.post(
        "/predict",
        json={**VALID, "age": 7}
    )

    assert r.status_code == 422


# ==========================================
# 6. Tester les métriques Prometheus
# ==========================================

def test_metrics_endpoint(client):

    client.post("/predict", json=VALID)

    r = client.get("/metrics")

    assert "predictions_total" in r.text
