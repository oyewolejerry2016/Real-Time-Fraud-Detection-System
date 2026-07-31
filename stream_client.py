"""
Simulates a live transaction feed hitting the fraud-scoring API.
Run the API first (uvicorn main:app --port 8000), then run this script.
"""
import sys
import os
import requests
from collections import defaultdict, deque
from datetime import datetime

# Import the generator from src/
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from stream_simulator import stream_transactions

API_URL = "http://localhost:8000/score"

# Per-user rolling history of (timestamp, amount) to compute velocity features live
user_history = defaultdict(lambda: deque(maxlen=200))


def compute_live_features(txn):
    user_id = txn["user_id"]
    ts = datetime.fromisoformat(txn["timestamp"])
    history = user_history[user_id]

    txn_count_1h = sum(1 for (h_ts, _) in history if (ts - h_ts).total_seconds() <= 3600) + 1
    txn_count_24h = sum(1 for (h_ts, _) in history if (ts - h_ts).total_seconds() <= 86400) + 1

    recent_amounts = [amt for (h_ts, amt) in history if (ts - h_ts).total_seconds() <= 86400]
    avg_amount_24h = (sum(recent_amounts) + txn["amount"]) / (len(recent_amounts) + 1)

    if history:
        last_ts = history[-1][0]
        seconds_since_last_txn = (ts - last_ts).total_seconds()
    else:
        seconds_since_last_txn = 999999.0

    # Update history AFTER computing features (don't leak current txn into its own stats)
    history.append((ts, txn["amount"]))

    return {
        "txn_count_1h": float(txn_count_1h),
        "txn_count_24h": float(txn_count_24h),
        "avg_amount_24h": float(avg_amount_24h),
        "seconds_since_last_txn": float(seconds_since_last_txn),
    }


def run_stream(n_users=100, n_days=5, seed=123):
    print(f"Starting stream simulation ({n_users} users, {n_days} days)...\n")

    count = 0
    flagged_count = 0
    fraud_count = 0

    for txn in stream_transactions(n_users=n_users, n_days=n_days, seed=seed, realtime=False):
        live_features = compute_live_features(txn)

        payload = {
            "transaction_id": txn["transaction_id"],
            "user_id": txn["user_id"],
            "timestamp": txn["timestamp"],
            "amount": txn["amount"],
            "merchant_category": txn["merchant_category"],
            "merchant_country": txn["merchant_country"],
            "card_present": txn["card_present"],
            "distance_from_home": txn["distance_from_home"],
            **live_features,
        }

        try:
            response = requests.post(API_URL, json=payload, timeout=5)
            result = response.json()
        except requests.exceptions.ConnectionError:
            print("ERROR: Can't reach the API. Is uvicorn running on port 8000?")
            return

        count += 1
        actual_fraud = txn["is_fraud"] == 1
        if actual_fraud:
            fraud_count += 1

        if result["flagged"]:
            flagged_count += 1
            correctness = "CORRECT" if actual_fraud else "FALSE ALARM"
            print(f"[FLAGGED] txn={txn['transaction_id'][:8]} user={txn['user_id']} "
                  f"amount=${txn['amount']:.2f} prob={result['fraud_probability']:.3f} "
                  f"actual_fraud={actual_fraud} ({correctness})")

        if count % 5000 == 0:
            print(f"... processed {count} transactions so far ...")

    print(f"\nDone. Processed {count} transactions.")
    print(f"Actual fraud in stream: {fraud_count}")
    print(f"Flagged by model: {flagged_count}")


if __name__ == "__main__":
    run_stream(n_users=100, n_days=5, seed=123)
