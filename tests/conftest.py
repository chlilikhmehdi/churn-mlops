
import pytest

from src.make_dataset import make_dataset
from src.preprocessing import (
    FEATURES,
    TARGET,
    build_model,
)


@pytest.fixture(scope="session")
def small_model():
    """Petit modèle entraîné pour les tests."""

    # 1. Créer 300 clients fictifs
    df = make_dataset(n=300, seed=0)

    # 2. Séparer les entrées X et la cible y
    X = df[FEATURES]
    y = df[TARGET]

    # 3. Construire un petit modèle
    model = build_model(
        n_estimators=10,
        max_depth=3
    )

    # 4. Entraîner le modèle
    model.fit(X, y)

    # 5. Retourner le modèle entraîné
    return model
