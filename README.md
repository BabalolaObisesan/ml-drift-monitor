# ML Drift Monitor

A production-ML safety net: train a model, **register it as a versioned, self-describing artifact**, then monitor live data for distribution drift — catching the moment the world shifts out from under the model, *before* performance quietly degrades.

Models don't fail with an error. They fail silently when production data drifts away from training data. This is the system that catches that.

---

## What it reports

Run on a production batch where spend rose and accounts skewed newer:

| Feature | PSI | KS p-value | Status |
|---|---|---|---|
| amount | 0.35 | 0.000 | 🔴 **SIGNIFICANT** |
| account_age_days | 6.44 | 0.000 | 🔴 **SIGNIFICANT** |
| n_items | 0.01 | 0.81 | 🟢 stable |
| hour_of_day | 0.01 | 0.78 | 🟢 stable |

**Prediction drift:** mean fraud score moved 0.33 → 0.66 (**+101%**)
**Verdict:** `RETRAIN RECOMMENDED`

It correctly flags the two drifted features, leaves the two stable ones alone, and catches that the model's own output distribution doubled — the early-warning signal that degradation is coming.

![Drift](images/drift.png)

---

## How drift is measured

- **PSI (Population Stability Index)** — how far a feature's distribution moved vs training. Standard thresholds: `<0.1` stable · `0.1–0.25` moderate · `>0.25` significant. Implemented robustly (deduped quantile bins) so it works on discrete features too — the naive version reports nonsense on integer columns.
- **KS test** — a distribution-shape test with a p-value, complementing PSI's magnitude with a significance read.
- **Prediction drift** — the model's mean output vs its training-time mean. This is the leading indicator: input drift *might* hurt; output drift means the model is already behaving differently.

---

## The MLOps part: a model registry

`src/train.py` doesn't dump a loose pickle. It writes a **versioned registry entry**:

```
registry/
  registry.json            → {"latest": "v20260601"}
  v20260601/
    model.pkl
    metadata.json          → version, train AUC, feature schema,
                             reference distributions for drift
```

The reference distributions are captured *at training time* and travel with the model, so the monitor always compares against the exact data the deployed model learned from — not a guess.

---

## Stack

`Python` · `scikit-learn` · `SciPy` · model registry / versioning · PSI + KS drift detection

---

## Run it

```bash
pip install -r requirements.txt
python src/train.py     # train + register a versioned model
python src/monitor.py   # score a production batch for drift → reports/drift_report.json
```

`src/monitor.py` exits with a verdict, so it drops into a scheduled job (Airflow, cron, CI) that pages or triggers retraining when drift crosses threshold.

---

## Notes

- **Drift ≠ bad model**, but drift ≠ ignore either: it's the trigger to investigate or retrain before the silent accuracy decay shows up in business metrics.
- Output/prediction drift is deliberately separated from input drift because it's the signal that matters most — a model can tolerate input drift it's robust to, but a shifted score distribution is always worth a look.
