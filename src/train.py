
import json
import os
import subprocess

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml

from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.preprocessing import FEATURES, TARGET, build_model, clean_data


# ============================================================
# 1. CHARGEMENT DES PARAMÈTRES
# ============================================================

# Lire le fichier params.yaml et récupérer la section "train".
# Exemple : n_trials = 20, test_size = 0.2, seed = 42.
with open("params.yaml", "r") as file:
    PARAMS = yaml.safe_load(file)["train"]


# ============================================================
# 2. RÉCUPÉRATION DU COMMIT GIT
# ============================================================

def git_commit() -> str:
    """
    Récupère le hash du dernier commit Git.
    Cela permet de savoir avec quelle version du code
    le modèle a été entraîné.
    """
    try:
        result = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        )

        return result.decode().strip()

    except Exception:
        # Si Git n'est pas disponible, retourner "unknown".
        return "unknown"


# ============================================================
# 3. RÉCUPÉRATION DU HASH DVC
# ============================================================

def data_md5() -> str:
    """
    Récupère le hash MD5 du dataset depuis son fichier DVC.
    Cela permet d'identifier précisément la version des données.
    """
    try:
        with open("data/raw.csv.dvc", "r") as file:
            meta = yaml.safe_load(file)

        return meta["outs"][0]["md5"]

    except Exception:
        return "unknown"


# ============================================================
# 4. RÉCUPÉRATION DE LA VERSION DU MODÈLE
# ============================================================

def latest_version(run_id: str) -> int:
    """
    Récupère la version du modèle enregistrée dans MLflow
    à partir du run_id correspondant.
    """
    client = MlflowClient(
        tracking_uri=mlflow.get_tracking_uri()
    )

    versions = client.search_model_versions(
        f"run_id='{run_id}'"
    )

    # Vérifier qu'une version a bien été trouvée.
    if not versions:
        raise ValueError(
            f"Aucune version trouvée pour le run {run_id}"
        )

    return int(versions[0].version)


# ============================================================
# 5. FONCTION PRINCIPALE
# ============================================================

def main():

    # --------------------------------------------------------
    # 5.1 Charger et nettoyer les données
    # --------------------------------------------------------

    # Lire le fichier CSV.
    df = pd.read_csv("data/raw.csv")

    # Nettoyer les données : traitement des valeurs manquantes,
    # suppression ou correction des données invalides, etc.
    df = clean_data(df)

    # FEATURES : colonnes utilisées comme entrées du modèle.
    # TARGET : colonne que le modèle doit prédire (churn).
    X = df[FEATURES]
    y = df[TARGET]


    # --------------------------------------------------------
    # 5.2 Séparer les données en train et test
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["test_size"],  # 20 % pour le test
        random_state=PARAMS["seed"],    # Résultats reproductibles
        stratify=y                      # Conserver la proportion des classes
    )


    # ========================================================
    # 6. OPTIMISATION DES HYPERPARAMÈTRES AVEC OPTUNA
    # ========================================================

    def objective(trial):
        """
        Fonction exécutée par Optuna à chaque essai (trial).
        Elle choisit des hyperparamètres, entraîne le modèle
        et retourne son score AUC moyen.
        """

        # Optuna propose différentes valeurs pour les paramètres.
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 3, 15
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 20
            ),
        }

        # Créer un run MLflow enfant pour enregistrer cet essai.
        with mlflow.start_run(
            nested=True,
            run_name=f"trial-{trial.number}"
        ):

            # Validation croisée en 3 parties.
            # Le modèle est évalué sur 3 découpages différents.
            scores = cross_val_score(
                build_model(**params),
                X_train,
                y_train,
                cv=3,
                scoring="roc_auc"
            )

            # Calculer la moyenne des 3 scores AUC.
            auc = scores.mean()

            # Enregistrer les hyperparamètres dans MLflow.
            mlflow.log_params(params)

            # Enregistrer le score obtenu.
            mlflow.log_metric("cv_auc", auc)

        # Optuna utilise ce score pour comparer les essais.
        return auc


    # ========================================================
    # 7. LANCER L'OPTIMISATION
    # ========================================================

    # Créer ou sélectionner l'expérience MLflow.
    mlflow.set_experiment("churn-optuna")

    # Créer un run parent qui regroupe tous les essais.
    with mlflow.start_run(run_name="optuna-search") as run:

        # Créer une étude Optuna.
        # direction="maximize" signifie qu'on cherche
        # à obtenir le meilleur score AUC possible.
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=PARAMS["seed"]
            )
        )

        # Lancer le nombre d'essais défini dans params.yaml.
        study.optimize(
            objective,
            n_trials=PARAMS["n_trials"]
        )


        # ----------------------------------------------------
        # 7.1 Récupérer les meilleurs hyperparamètres
        # ----------------------------------------------------

        best_params = study.best_params
        best_cv_auc = study.best_value

        print("Meilleurs paramètres :", best_params)
        print("Meilleur CV AUC :", best_cv_auc)


        # ====================================================
        # 8. ENTRAÎNEMENT DU MODÈLE FINAL
        # ====================================================

        # Construire le modèle avec les meilleurs paramètres.
        model = build_model(**best_params)

        # Entraîner le modèle sur toutes les données d'entraînement.
        model.fit(X_train, y_train)


        # ====================================================
        # 9. ÉVALUATION SUR LES DONNÉES DE TEST
        # ====================================================

        # Prédire les probabilités d'appartenance à la classe 1.
        # La colonne [:, 1] correspond à la probabilité de churn.
        y_proba = model.predict_proba(X_test)[:, 1]

        # Calculer le score AUC sur les données de test.
        test_auc = roc_auc_score(y_test, y_proba)

        print(f"Test AUC : {test_auc:.4f}")


        # ====================================================
        # 10. ENREGISTREMENT DANS MLFLOW
        # ====================================================

        # Enregistrer les meilleurs hyperparamètres.
        mlflow.log_params(best_params)

        # Enregistrer les métriques d'évaluation.
        mlflow.log_metrics({
            "best_cv_auc": best_cv_auc,
            "test_auc": test_auc
        })

        # Enregistrer les informations permettant
        # de retrouver la version du code et des données.
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_md5": data_md5()
        })


        # ----------------------------------------------------
        # 10.1 Enregistrer et enregistrer au Model Registry
        # ----------------------------------------------------

     
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="churn_model",
            input_example=X_test.head(3),

            # Types autorisés pour charger notre modèle sklearn
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ]
        )



        # ====================================================
        # 11. CRÉER LE FICHIER metrics.json
        # ====================================================

        # Préparer les résultats à sauvegarder.
        metrics = {
            "test_auc": round(test_auc, 4),
            "best_cv_auc": round(best_cv_auc, 4),
            "run_id": run.info.run_id,
            "model_version": latest_version(run.info.run_id)
        }

        # Créer le dossier metrics s'il n'existe pas.
        os.makedirs("metrics", exist_ok=True)

        # Écrire les résultats dans un fichier JSON.
        with open("metrics/metrics.json", "w") as file:
            json.dump(metrics, file, indent=2)

        print("\nEntraînement terminé !")
        print("Résultats :", metrics)


# ============================================================
# 12. POINT D'ENTRÉE DU PROGRAMME
# ============================================================

if __name__ == "__main__":

    # Réduire les messages d'information d'Optuna.
    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    # Exécuter la fonction principale.
    main()
