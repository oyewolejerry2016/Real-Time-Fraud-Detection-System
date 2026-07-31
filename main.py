"""
FastAPI service that scores incoming transactions for fraud probability.
Run with: uvicorn main:app --reload --port 8000
"""
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Real-Time Fraud Detection API")

# Load model + expected feature columns once at startup, not per-request
model = joblib.load("fraud_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Decision threshold - the probability above which we flag a transaction.
FRAUD_THRESHOLD = 0.5


class Transaction(BaseModel):
    transaction_id: str
    user_id: int
    timestamp: str
    amount: float
    merchant_category: str
    merchant_country: str
    card_present: bool
    distance_from_home: float
    # Behavioral features computed upstream (in a real system, a feature
    # store would provide these; here, the stream client computes them live)
    txn_count_1h: float = 1.0
    txn_count_24h: float = 1.0
    avg_amount_24h: float = 0.0
    seconds_since_last_txn: float = 999999.0


def build_feature_row(txn: Transaction) -> pd.DataFrame:
    """Converts a raw transaction into the exact one-hot encoded row shape
    the model was trained on."""
    row = {col: 0 for col in feature_columns}

    row["amount"] = txn.amount
    row["card_present"] = int(txn.card_present)
    row["distance_from_home"] = txn.distance_from_home
    row["txn_count_1h"] = txn.txn_count_1h
    row["txn_count_24h"] = txn.txn_count_24h
    row["avg_amount_24h"] = txn.avg_amount_24h
    row["seconds_since_last_txn"] = txn.seconds_since_last_txn

    cat_col = f"cat_{txn.merchant_category}"
    if cat_col in row:
        row[cat_col] = 1

    country_col = f"country_{txn.merchant_country}"
    if country_col in row:
        row[country_col] = 1

    return pd.DataFrame([row], columns=feature_columns)


@app.get("/")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/score")
def score_transaction(txn: Transaction):
    X = build_feature_row(txn)
    fraud_probability = float(model.predict_proba(X)[0, 1])
    is_flagged = fraud_probability >= FRAUD_THRESHOLD

    return {
        "transaction_id": txn.transaction_id,
        "user_id": txn.user_id,
        "fraud_probability": round(fraud_probability, 4),
        "flagged": is_flagged,
        "threshold_used": FRAUD_THRESHOLD,
    }
