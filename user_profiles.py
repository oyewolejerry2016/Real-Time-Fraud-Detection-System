"""
Generates synthetic user profiles with realistic, individualized spending behavior.
Each profile drives what "normal" looks like for that user, so fraud can later be
defined as a deviation from it (rather than an arbitrary global rule).
"""
import random
import numpy as np

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "gas_station", "pharmacy", "electronics",
    "online_retail", "travel", "entertainment", "utilities", "clothing",
]

COUNTRIES = ["US", "CA", "GB", "DE", "FR", "NG", "IN", "BR", "AU", "JP"]


class UserProfile:
    """Represents one synthetic cardholder's typical behavior."""

    def __init__(self, user_id: int, rng: random.Random):
        self.user_id = user_id
        self.rng = rng
        self.home_country = rng.choice(COUNTRIES)

        # Each user has 2-4 "usual" merchant categories they spend most of their
        # money in, with the rest spread thinly across others.
        n_favorites = rng.randint(2, 4)
        self.favorite_categories = rng.sample(MERCHANT_CATEGORIES, n_favorites)

        # Typical spend amount is log-normal (most transactions small, a few large)
        self.avg_amount = rng.uniform(15, 150)
        self.amount_sigma = rng.uniform(0.3, 0.8)

        # Typical active hours (e.g. a 9-5 shopper vs a night owl)
        self.active_hour_center = rng.uniform(8, 22)
        self.active_hour_spread = rng.uniform(2, 5)

        # Average number of transactions this user makes per day
        self.daily_txn_rate = rng.uniform(0.5, 5)

        # Card-present ratio (some users shop mostly online, some mostly in-store)
        self.card_present_ratio = rng.uniform(0.2, 0.9)

    def sample_category(self) -> str:
        if self.rng.random() < 0.75:
            return self.rng.choice(self.favorite_categories)
        return self.rng.choice(MERCHANT_CATEGORIES)

    def sample_amount(self, category: str) -> float:
        base = np.random.lognormal(mean=np.log(self.avg_amount), sigma=self.amount_sigma)
        # Some categories run structurally higher (travel, electronics)
        multiplier = {"travel": 4.0, "electronics": 2.5}.get(category, 1.0)
        return round(base * multiplier, 2)

    def sample_hour(self) -> float:
        hour = np.random.normal(self.active_hour_center, self.active_hour_spread)
        return float(np.clip(hour, 0, 23.999))

    def sample_country(self) -> str:
        # Occasionally a legitimate transaction abroad (travel), rare otherwise
        if self.rng.random() < 0.03:
            return self.rng.choice(COUNTRIES)
        return self.home_country

    def sample_card_present(self) -> bool:
        return self.rng.random() < self.card_present_ratio


def generate_user_profiles(n_users: int, seed: int = 42):
    rng = random.Random(seed)
    np.random.seed(seed)
    return [UserProfile(uid, rng) for uid in range(1, n_users + 1)]
