"""Génère un jeu de données synthétique de churn (reproductible grâce à la graine)."""

from pathlib import Path
import numpy as np
import pandas as pd


def make_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 81, n)
    gender = rng.choice(["Male", "Female"], n, p=[0.5, 0.5])
    tenure = rng.integers(0, 73, n)
    monthly_charges = np.round(rng.uniform(20, 120, n), 2)

    # Le churn augmente avec le prix et baisse avec l'ancienneté et l'âge
    logit = (
        -1.0
        + 0.035 * (monthly_charges - 70)
        - 0.06 * (tenure - 36)
        - 0.02 * (age - 45)
    )
    probs = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "gender": gender,
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "churn": churn,
        }
    )
    return df.drop_duplicates().reset_index(drop=True)


if __name__ == "__main__":
    output_path = Path("data/raw.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = make_dataset()
    df.to_csv(output_path, index=False)
    print(f"data/raw.csv : {len(df)} lignes, taux de churn = {df['churn'].mean():.1%}")