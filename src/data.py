"""Dataset loading / generation for the fraud detection model.

The feature set matches the public Kaggle dataset "Credit Card Fraud"
(card_transdata.csv). If you download that CSV into data/, training uses it.
Otherwise a realistic synthetic dataset with the same columns is generated.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "distance_from_home",
    "distance_from_last_transaction",
    "ratio_to_median_purchase_price",
    "repeat_retailer",
    "used_chip",
    "used_pin_number",
    "online_order",
]
TARGET = "fraud"


def _block(rng, m, fraud):
    if fraud:
        return {
            "distance_from_home": rng.lognormal(3.4, 1.2, m),
            "distance_from_last_transaction": rng.lognormal(1.8, 1.2, m),
            "ratio_to_median_purchase_price": rng.lognormal(1.5, 0.7, m),
            "repeat_retailer": rng.binomial(1, 0.85, m),
            "used_chip": rng.binomial(1, 0.25, m),
            "used_pin_number": rng.binomial(1, 0.03, m),
            "online_order": rng.binomial(1, 0.93, m),
        }
    return {
        "distance_from_home": rng.lognormal(2.3, 1.1, m),
        "distance_from_last_transaction": rng.lognormal(0.5, 1.2, m),
        "ratio_to_median_purchase_price": rng.lognormal(-0.1, 0.7, m),
        "repeat_retailer": rng.binomial(1, 0.88, m),
        "used_chip": rng.binomial(1, 0.36, m),
        "used_pin_number": rng.binomial(1, 0.11, m),
        "online_order": rng.binomial(1, 0.62, m),
    }


def generate_transactions(n=50_000, fraud_rate=0.087, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(n * fraud_rate)
    legit = pd.DataFrame(_block(rng, n - n_fraud, fraud=False))
    legit[TARGET] = 0
    fraud = pd.DataFrame(_block(rng, n_fraud, fraud=True))
    fraud[TARGET] = 1
    df = pd.concat([legit, fraud], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_dataset(path: str | None = None) -> pd.DataFrame:
    candidate = Path(path) if path else Path("data/card_transdata.csv")
    if candidate.exists():
        print(f"Loading real dataset from {candidate}")
        df = pd.read_csv(candidate)
        df[TARGET] = df[TARGET].astype(int)
        return df[FEATURES + [TARGET]]
    print("No CSV found - generating synthetic transaction data")
    return generate_transactions()
