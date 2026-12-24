
import os
import time
from typing import Literal

import mlflow.sklearn
import pandas as pd

from fastapi import Depends, FastAPI
from fastapi.responses import Response

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest
)

from pydantic import BaseModel, Field


# ==========================================
# 1. Configuration
# ==========================================

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/churn_model@production"
)

app = FastAPI(title="Churn API")


# ==========================================
# 2. Prometheus Metrics
# ==========================================

# Compteur du nombre total de prédictions
PREDICTIONS = Counter(
    "predictions_total",
    "Nombre total de prédictions",
    ["result"]
)

# Mesure le temps d'exécution des prédictions
LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latence des prédictions"
)


# ==========================================
# 3. Chargement du modèle MLflow
# ==========================================

_model = None


def get_model():
    global _model

    # Charger le modèle uniquement au premier appel
    if _model is None:
        _model = mlflow.sklearn.load_model(MODEL_URI)

    return _model


# ==========================================
# 4. Validation des données avec Pydantic
# ==========================================

class Customer(BaseModel):

    age: int = Field(ge=18, le=100)

    gender: Literal["M", "F", "Other"]

    tenure: int = Field(ge=0, le=72)

    monthly_charges: float = Field(gt=0)


# ==========================================
# 5. Route Health
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# ==========================================
# 6. Route Prediction
# ==========================================

@app.post("/predict")
def predict(
    customer: Customer,
    model=Depends(get_model)
):

    # Début du chronométrage
    start = time.perf_counter()

    # Transformer les données en DataFrame
    X = pd.DataFrame([
        customer.model_dump()
    ])

    # Calculer la probabilité de churn
    proba = float(
        model.predict_proba(X)[0, 1]
    )

    # Décision avec un seuil de 0.5
    pred = int(proba >= 0.5)

    # Mettre à jour le compteur Prometheus
    PREDICTIONS.labels(
        result=str(pred)
    ).inc()

    # Enregistrer la durée de prédiction
    LATENCY.observe(
        time.perf_counter() - start
    )

    # Retourner la réponse JSON
    return {
        "churn_prediction": pred,
        "churn_probability": round(proba, 4)
    }


# ==========================================
# 7. Route Metrics
# ==========================================

@app.get("/metrics")
def metrics():

    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
