# Real-Time Fraud Detection System

A system that scores credit card transactions for fraud probability in real
time, built on synthetic data designed to mimic realistic fraud patterns and
class imbalance.

## Why synthetic data instead of Kaggle

The standard Kaggle credit card fraud dataset anonymizes its features into
meaningless `V1...V28` PCA columns, making it impossible to reason about *why*
a transaction looks fraudulent. This project generates its own data instead,
so every feature (amount, category, country, card-present, distance from
home) stays interpretable — and a live streaming demo becomes possible, since
the data isn't a static historical snapshot.

## Dataset summary

- **1,000 synthetic users**, each with their own spending profile (home
  country, favorite merchant categories, typical amounts, active hours)
- **90 days, 245,682 transactions, 0.465% fraud rate** — matches real-world
  card fraud rates (0.1–0.5%)
- **Three fraud patterns modeled:**
  - `card_testing` — rapid burst of tiny (<$5) online charges, seconds apart
  - `account_takeover` — 1-3 large charges, foreign country, card-not-present
  - `lost_stolen_card` — burst of medium/large in-person charges, unfamiliar
    location, over minutes

## EDA findings

- **Amount distribution is bimodal for fraud** — tiny card-testing charges
  and large takeover/stolen-card charges straddle the legit hump in the
  middle. Raw amount alone is therefore a weak, misleading feature.
- **Distance from home is the single strongest raw signal** — legit
  transactions cluster tightly at 0, fraud spreads across large distances
  with almost no spike at 0.
- **`online_retail` has a ~2.8% fraud rate**, roughly 4-5x higher than any
  other merchant category.
- **Fraud rate spikes overnight**, but this is a denominator effect (much
  less legit traffic overnight, so the same fraud volume makes up a bigger
  share of a smaller pie) rather than fraudsters preferring nighttime.

## Feature engineering

Added behavioral/velocity features computed per user:
- `txn_count_1h` / `txn_count_24h` — transaction count in recent windows
- `avg_amount_24h` — rolling average spend
- `seconds_since_last_txn` — time gap since the user's previous transaction

These were necessary because single-row features can't capture burst
patterns like card testing, which is defined by behavior *across* rows.

## Modeling results

| Model               | PR-AUC | Precision | Recall |
|---------------------|--------|-----------|--------|
| Logistic Regression | 0.604  | 0.103     | 0.922  |
| Random Forest       | 0.964  | 0.614     | 0.972  |
| XGBoost             | 0.976  | 0.817     | 0.967  |

**Why PR-AUC instead of ROC-AUC:** with fraud at under 0.5% of transactions,
ROC-AUC is flattered by the huge number of true negatives. PR-AUC only cares
about ranking the positive (fraud) cases well, which is a much more honest
metric for rare-event problems.

**Why XGBoost beat Logistic Regression by such a wide margin:** the
strongest features (velocity, distance) behave more like threshold effects
than straight lines — a linear model can't capture "under 30 seconds since
last transaction is suspicious" the way a tree-based model naturally can.

### Recall by fraud type (XGBoost)

| Fraud type         | Recall |
|---------------------|--------|
| card_testing         | 99.1%  |
| account_takeover     | 95.7%  |
| lost_stolen_card     | 91.7%  |

`lost_stolen_card` is hardest to catch because it's card-present and
moderately timed — it looks the most like ordinary shopping.

## Feature importance and the ablation study

Feature importance revealed `distance_from_home` accounted for roughly 75%
of the model's total importance — because the data generator made nearly
all fraud happen far from a user's home country.

**Ablation test:** retraining the model *without* `distance_from_home`:

| Metric              | Full model | Without distance_from_home |
|---------------------|-----------|------------------------------|
| PR-AUC               | 0.976     | 0.879                        |
| Precision            | 0.817     | 0.330                        |
| Recall               | 0.967     | 0.900                        |
| `lost_stolen_card` recall | 91.7% | 66.7%                    |

**Honest conclusion:** the full model's headline score is partly inflated by
how cleanly the synthetic data ties fraud to geographic distance. A
production system would need richer behavioral signals to catch fraud that
happens close to home, since real fraud isn't always distant.

## Real-time system architecture

Two components make this a live system rather than just a notebook model:

- **`api/main.py`** — a FastAPI service that loads the trained XGBoost model
  once at startup and exposes a `/score` endpoint, returning a fraud
  probability and flag decision for each transaction.
- **`api/stream_client.py`** — simulates a live transaction feed by pulling
  from the generator, computing velocity features on the fly per user (as a
  real system would, from a feature store), and sending each transaction to
  the API for scoring.

## Live demo result

A test run processed **1,270 transactions**, containing **18 real fraud
cases** — the model correctly flagged **all 18, with zero false alarms** in
that run.

## Known limitations / what a real production system would add

- Model relies heavily on one feature (`distance_from_home`) — a production
  system would need richer, more redundant behavioral signals
- No feedback loop or retraining pipeline — real fraud systems continuously
  retrain on newly confirmed labels as fraud patterns evolve
- No monitoring for model drift, alert volume, or latency
- Runs sequentially, one transaction at a time — a real system needs to
  handle thousands of transactions per second
- Synthetic fraud patterns are static and non-adversarial, unlike real
  fraudsters who actively adapt to evade whatever a model currently catches

## How to run it

```bash
pip install -r requirements.txt

# Generate data (or use the provided data/transactions.csv)
python src/stream_simulator.py

# Explore & train models
# Open notebooks/01_eda.ipynb

# Run the live demo (two terminals)
# Terminal 1:
cd api && uvicorn main:app --reload --port 8000
# Terminal 2:
cd api && python stream_client.py
```

## Project structure

```
fraud_detection/
├── README.md
├── requirements.txt
├── data/
│   └── transactions.csv        # generated dataset (245,682 rows)
├── src/
│   ├── user_profiles.py        # per-user spending behavior profiles
│   ├── transaction_generator.py# legit + 3 fraud pattern generators
│   └── stream_simulator.py     # batch dataset builder + live stream generator
├── notebooks/
│   └── 01_eda.ipynb            # EDA, feature engineering, modeling
└── api/
    ├── main.py                 # FastAPI scoring service
    └── stream_client.py        # simulated live feed -> API client
```
