
import pandas as pd
import pandera as pa
from pandera import Column, DataFrameSchema, Check


# 1. Definition du contrat de donnees
schema = DataFrameSchema(
    {
        "age": Column(
            int,
            Check.in_range(18, 100)
        ),

        "gender": Column(
            str,
            Check.isin(["Male", "Female"])
        ),

        "tenure": Column(
            int,
            Check.in_range(0, 72)
        ),

        "monthly_charges": Column(
            float,
            Check.gt(0)
        ),

        "churn": Column(
            int,
            Check.isin([0, 1])
        ),
    },
    strict=True,
    coerce=True
)


# 2. Fonction de validation
def validate(path: str = "data/raw.csv") -> pd.DataFrame:

    # Lire le fichier CSV
    df = pd.read_csv(path)

    # Verifier les donnees avec Pandera
    schema.validate(df, lazy=True)

    # Afficher le resultat
    print(
        f"Validation OK : {len(df)} lignes, "
        f"{len(df.columns)} colonnes"
    )   
    with open("data/validated.flag", "w") as f:
        f.write("validated")



    # Retourner le DataFrame valide
    return df


# 3. Execution directe du script
if __name__ == "__main__":
    validate()
