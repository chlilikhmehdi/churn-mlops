import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM_COLS = ["age", "tenure", "monthly_charges"]
CAT_COLS = ["gender"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "churn"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage simple : NaN numériques -> médiane, NaN texte -> 'Other'."""
    df = df.copy()
    for col in FEATURES:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Other")
    return df


def build_model(**params) -> Pipeline:
    """Pipeline complet : le même objet fait le preprocessing à l'entraînement ET au serving."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )

    clf = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    return Pipeline([("prep", preprocessor), ("clf", clf)])