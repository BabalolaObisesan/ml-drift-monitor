"""
Train a model and register it.

The registry is a versioned directory of model artifacts + metadata
(training metrics, the feature schema, and the training feature
distributions used later as the drift reference). Treating the model as a
versioned, self-describing artifact -- not a loose pickle -- is the MLOps
discipline this repo demonstrates.
"""
import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG = f"{ROOT}/registry"
FEATURES = ["amount", "n_items", "account_age_days", "hour_of_day"]
RNG = np.random.default_rng(0)


def training_data(n=8000):
    amount = RNG.gamma(2, 60, n)
    n_items = RNG.poisson(3, n) + 1
    account_age = RNG.uniform(1, 1000, n)
    hour = RNG.integers(0, 24, n)
    # label: high amount + young account + odd hours => higher fraud risk
    z = (0.015 * amount - 0.004 * account_age
         + 0.5 * ((hour < 6) | (hour > 22)).astype(float)
         + 0.1 * n_items - 2.5 + RNG.normal(0, 0.5, n))
    y = (1 / (1 + np.exp(-z)) > RNG.uniform(0, 1, n)).astype(int)
    return pd.DataFrame({"amount": amount.round(2), "n_items": n_items,
                         "account_age_days": account_age.round(1),
                         "hour_of_day": hour, "is_fraud": y})


def main():
    df = training_data()
    X, y = df[FEATURES], df["is_fraud"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=8,
                                   class_weight="balanced", random_state=42)
    model.fit(Xtr, ytr)
    auc = roc_auc_score(yte, model.predict_proba(Xte)[:, 1])

    version = datetime(2026, 6, 1).strftime("v%Y%m%d")
    vdir = f"{REG}/{version}"
    os.makedirs(vdir, exist_ok=True)
    with open(f"{vdir}/model.pkl", "wb") as f:
        pickle.dump(model, f)

    # reference data for drift detection: a capped sample of training values
    # per feature (robust PSI compares full distributions, not just bins)
    ref_n = min(2000, len(df))
    ref_df = df.sample(ref_n, random_state=1)
    reference = {c: {"sample": ref_df[c].tolist(),
                     "mean": float(df[c].mean()), "std": float(df[c].std())}
                 for c in FEATURES}
    reference["_prediction"] = {
        "mean_score": float(model.predict_proba(X)[:, 1].mean())}

    metadata = {
        "version": version,
        "created_at": datetime(2026, 6, 1).isoformat(),
        "features": FEATURES,
        "train_roc_auc": round(float(auc), 4),
        "n_train": len(df),
        "reference_distributions": reference,
    }
    json.dump(metadata, open(f"{vdir}/metadata.json", "w"), indent=2)
    json.dump({"latest": version}, open(f"{REG}/registry.json", "w"), indent=2)
    print(f"Registered model {version} · train ROC-AUC = {auc:.4f}")


if __name__ == "__main__":
    main()
