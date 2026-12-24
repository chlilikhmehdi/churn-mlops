
import json
import sys

import yaml
from mlflow import MlflowClient


# 1. Lire le seuil minimal autorisé
with open("params.yaml", "r") as f:
    min_auc = yaml.safe_load(f)["gate"]["min_auc"]

# 2. Lire les métriques du modèle entraîné
with open("metrics/metrics.json", "r") as f:
    m = json.load(f)

# 3. Vérifier si le modèle respecte le seuil
if m["test_auc"] < min_auc:
    print(
        f"ÉCHEC : AUC {m['test_auc']} < {min_auc}. "
        f"Version {m['model_version']} non promue."
    )
    sys.exit(1)

# 4. Promouvoir le modèle dans MLflow
client = MlflowClient()

client.set_registered_model_alias(
    name="churn_model",
    alias="production",
    version=str(m["model_version"])
)

print(
    f"OK : AUC {m['test_auc']} >= {min_auc}. "
    f"churn_model v{m['model_version']} -> @production"
)
