"""
Monitor a production batch for drift against the registered model's
reference distributions.

Two standard tests per feature:
  - PSI (Population Stability Index): how much a feature's distribution
    shifted vs training. Industry rule of thumb: <0.1 stable, 0.1-0.25
    moderate, >0.25 significant drift.
  - KS test: distribution-shape change with a p-value.

Plus prediction drift: did the model's average score move? That's the
early-warning sign that performance is about to degrade -- before labels
(and the damage) ever arrive.
"""
import json
import os

import numpy as np
import pandas as pd
import pickle
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REG = f"{ROOT}/registry"
RNG = np.random.default_rng(99)


def production_batch(n=4000):
    """A 'today' batch with injected drift: bigger amounts, younger accounts."""
    amount = RNG.gamma(2, 95, n)               # drift: spend up ~60%
    n_items = RNG.poisson(3, n) + 1            # stable
    account_age = RNG.uniform(1, 400, n)       # drift: newer accounts
    hour = RNG.integers(0, 24, n)              # stable
    return pd.DataFrame({"amount": amount.round(2), "n_items": n_items,
                         "account_age_days": account_age.round(1),
                         "hour_of_day": hour})


def psi(reference_sample, current, n_bins=10, eps=1e-6):
    """PSI between a reference sample and the current batch over shared bins."""
    ref = np.asarray(reference_sample, dtype=float)
    cur = np.asarray(current, dtype=float)
    # bin edges from reference quantiles, deduped (handles discrete features)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:                       # near-constant feature
        edges = np.array([ref.min(), ref.mean(), ref.max() + 1e-9])
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref) + eps
    cur_pct = np.histogram(cur, bins=edges)[0] / len(cur) + eps
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def main():
    latest = json.load(open(f"{REG}/registry.json"))["latest"]
    meta = json.load(open(f"{REG}/{latest}/metadata.json"))
    model = pickle.load(open(f"{REG}/{latest}/model.pkl", "rb"))
    ref = meta["reference_distributions"]
    feats = meta["features"]

    batch = production_batch()
    results = []
    for c in feats:
        p = psi(ref[c]["sample"], batch[c].values)
        ks_stat, ks_p = stats.ks_2samp(batch[c].values, np.asarray(ref[c]["sample"]))
        status = "SIGNIFICANT" if p > 0.25 else "MODERATE" if p > 0.1 else "stable"
        results.append({"feature": c, "psi": round(p, 3),
                        "ks_pvalue": round(float(ks_p), 4), "status": status})

    pred_now = float(model.predict_proba(batch[feats])[:, 1].mean())
    pred_ref = ref["_prediction"]["mean_score"]
    pred_drift = round((pred_now - pred_ref) / pred_ref * 100, 1)

    report = {
        "model_version": latest,
        "feature_drift": results,
        "prediction_drift": {
            "reference_mean_score": round(pred_ref, 4),
            "current_mean_score": round(pred_now, 4),
            "change_pct": pred_drift,
        },
        "verdict": "RETRAIN RECOMMENDED" if any(
            r["status"] == "SIGNIFICANT" for r in results) else "OK",
    }
    os.makedirs(f"{ROOT}/reports", exist_ok=True)
    json.dump(report, open(f"{ROOT}/reports/drift_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
