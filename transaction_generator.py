"""
Generates individual transaction records, both legitimate and fraudulent.

Fraud is modeled as three distinct, realistic patterns rather than a generic
"flip a label" approach — this matters because a model trained on fraud that
doesn't resemble real fraud patterns won't generalize, and it also gives you
something meaningful to discuss in a portfolio write-up:

1. CARD_TESTING     - bots validate stolen card numbers with a rapid burst of
                       tiny online purchases before attempting a big one.
2. ACCOUNT_TAKEOVER - attacker gains access and immediately makes 1-3 large,
                       out-of-pattern purchases (electronics/travel), often
                       from a different country, card-not-present.
3. LOST_STOLEN_CARD - a physically stolen card is used for a burst of
                       medium-to-large in-person purchases in an unfamiliar
                       location, in a short time window, before it's canceled.
"""
import uuid
import numpy as np
from datetime import datetime, timedelta

from user_profiles import MERCHANT_CATEGORIES, COUNTRIES


class TransactionGenerator:
    def __init__(self, users, seed: int = 42):
        self.users = {u.user_id: u for u in users}
        self.rng = np.random.RandomState(seed)

    # ---------- Legitimate transactions ----------

    def _make_txn(self, user, ts, amount, category, country, card_present,
                   is_fraud=False, fraud_type=None):
        home = user.home_country
        return {
            "transaction_id": str(uuid.uuid4()),
            "user_id": user.user_id,
            "timestamp": ts.isoformat(),
            "amount": round(float(amount), 2),
            "merchant_category": category,
            "merchant_country": country,
            "card_present": bool(card_present),
            "distance_from_home": 0.0 if country == home else float(self.rng.uniform(500, 9000)),
            "is_fraud": int(is_fraud),
            "fraud_type": fraud_type or "none",
        }

    def generate_legit_txn(self, user, ts):
        category = user.sample_category()
        amount = user.sample_amount(category)
        country = user.sample_country()
        card_present = user.sample_card_present()
        return self._make_txn(user, ts, amount, category, country, card_present)

    # ---------- Fraud patterns ----------

    def generate_card_testing_burst(self, user, start_ts):
        """A rapid sequence of tiny online purchases, seconds apart."""
        n = self.rng.randint(4, 10)
        txns = []
        ts = start_ts
        for _ in range(n):
            ts = ts + timedelta(seconds=int(self.rng.randint(3, 30)))
            amount = round(float(self.rng.uniform(0.50, 5.00)), 2)
            country = self.rng.choice(COUNTRIES)  # often routed through odd geographies
            txns.append(self._make_txn(
                user, ts, amount, "online_retail", country,
                card_present=False, is_fraud=True, fraud_type="card_testing",
            ))
        return txns

    def generate_account_takeover(self, user, start_ts):
        """1-3 large purchases in a burst, foreign country, card-not-present."""
        n = self.rng.randint(1, 3)
        txns = []
        ts = start_ts
        foreign = self.rng.choice([c for c in COUNTRIES if c != user.home_country])
        for _ in range(n):
            ts = ts + timedelta(minutes=int(self.rng.randint(1, 20)))
            category = self.rng.choice(["electronics", "travel"])
            amount = round(float(self.rng.uniform(800, 4000)), 2)
            txns.append(self._make_txn(
                user, ts, amount, category, foreign,
                card_present=False, is_fraud=True, fraud_type="account_takeover",
            ))
        return txns

    def generate_lost_stolen_card(self, user, start_ts):
        """Burst of medium/large in-person purchases somewhere unfamiliar."""
        n = self.rng.randint(3, 6)
        txns = []
        ts = start_ts
        foreign = self.rng.choice([c for c in COUNTRIES if c != user.home_country])
        for _ in range(n):
            ts = ts + timedelta(minutes=int(self.rng.randint(5, 45)))
            category = self.rng.choice(["electronics", "clothing", "restaurant", "entertainment"])
            amount = round(float(self.rng.uniform(100, 900)), 2)
            txns.append(self._make_txn(
                user, ts, amount, category, foreign,
                card_present=True, is_fraud=True, fraud_type="lost_stolen_card",
            ))
        return txns

    def generate_fraud_event(self, user, start_ts):
        fraud_type = self.rng.choice(
            ["card_testing", "account_takeover", "lost_stolen_card"],
            p=[0.4, 0.35, 0.25],
        )
        if fraud_type == "card_testing":
            return self.generate_card_testing_burst(user, start_ts)
        elif fraud_type == "account_takeover":
            return self.generate_account_takeover(user, start_ts)
        else:
            return self.generate_lost_stolen_card(user, start_ts)
