"""
Two ways to consume the generator:

1. build_batch_dataset()  -> a full historical CSV for offline model training
                              (what you'll use first, in a notebook).
2. stream_transactions()  -> a generator that yields transactions in
                              timestamp order, optionally paced to real time,
                              simulating a live feed for the FastAPI scoring
                              service later on.
"""
import time
import heapq
import numpy as np
from datetime import datetime, timedelta

from user_profiles import generate_user_profiles
from transaction_generator import TransactionGenerator


def _simulate_all_events(n_users=500, n_days=30, fraud_event_rate=0.003, seed=42):
    """
    Builds the full list of transactions (legit + fraud) across all users
    over n_days, then sorts by timestamp. fraud_event_rate is the probability
    a given user experiences a fraud EVENT (a burst, not a single txn) per day.
    """
    users = generate_user_profiles(n_users, seed=seed)
    gen = TransactionGenerator(users, seed=seed)
    rng = np.random.RandomState(seed)

    start_date = datetime(2026, 1, 1)
    all_txns = []

    for user in users:
        for day in range(n_days):
            day_start = start_date + timedelta(days=day)

            # Legit transactions for the day, Poisson-distributed around the
            # user's typical daily rate.
            n_txns_today = rng.poisson(user.daily_txn_rate)
            for _ in range(n_txns_today):
                hour = user.sample_hour()
                ts = day_start + timedelta(hours=hour)
                all_txns.append(gen.generate_legit_txn(user, ts))

            # Chance of a fraud event this day
            if rng.random() < fraud_event_rate:
                fraud_hour = rng.uniform(0, 24)
                fraud_ts = day_start + timedelta(hours=fraud_hour)
                all_txns.extend(gen.generate_fraud_event(user, fraud_ts))

    all_txns.sort(key=lambda t: t["timestamp"])
    return all_txns


def build_batch_dataset(n_users=500, n_days=30, fraud_event_rate=0.003, seed=42):
    """Returns a list[dict] of all transactions, sorted by time. Use this to
    write a CSV for offline model training/EDA."""
    return _simulate_all_events(n_users, n_days, fraud_event_rate, seed)


def stream_transactions(n_users=500, n_days=30, fraud_event_rate=0.003, seed=42,
                         realtime=False, speed_factor=3600):
    """
    Yields transactions one at a time in timestamp order.

    realtime=False -> yields as fast as possible (good for feeding a queue/API in a demo)
    realtime=True  -> sleeps between transactions scaled by speed_factor, so
                       speed_factor=3600 means 1 simulated hour passes per real second.
    """
    txns = _simulate_all_events(n_users, n_days, fraud_event_rate, seed)
    prev_ts = None
    for txn in txns:
        ts = datetime.fromisoformat(txn["timestamp"])
        if realtime and prev_ts is not None:
            gap_seconds = (ts - prev_ts).total_seconds()
            sleep_time = max(0.0, gap_seconds / speed_factor)
            time.sleep(min(sleep_time, 2.0))  # cap so demos don't stall
        prev_ts = ts
        yield txn


if __name__ == "__main__":
    # Quick smoke test: stream 20 transactions as-fast-as-possible
    count = 0
    for txn in stream_transactions(n_users=50, n_days=5, realtime=False):
        print(txn)
        count += 1
        if count >= 20:
            break
