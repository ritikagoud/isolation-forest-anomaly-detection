"""Generate the bundled example datasets (deterministic). Run: python generate_examples.py"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "examples"
rng = np.random.default_rng(7)


def clusters_2d() -> pd.DataFrame:
    """Two Gaussian clusters plus scattered outliers: the easiest case to eyeball."""
    normal = np.vstack([rng.normal([-3, -2], 0.9, (450, 2)), rng.normal([3, 3], 1.1, (450, 2))])
    outliers = rng.uniform(-9, 9, (30, 2))
    X = np.vstack([normal, outliers])
    labels = np.r_[np.zeros(len(normal)), np.ones(len(outliers))]
    return pd.DataFrame({"x": X[:, 0], "y": X[:, 1], "is_outlier": labels.astype(int)})


def card_transactions() -> pd.DataFrame:
    """Card transactions: ~2% fraud with large amounts at odd hours far from home."""
    n, n_fraud = 2000, 40
    amount = rng.lognormal(3.4, 0.7, n)
    hour = np.clip(rng.normal(14, 4.5, n), 0, 23.99)
    distance = rng.exponential(6, n)
    txn_24h = rng.poisson(2.2, n) + 1
    fraud = np.zeros(n, dtype=int)
    idx = rng.choice(n, n_fraud, replace=False)
    fraud[idx] = 1
    amount[idx] = rng.lognormal(6.0, 0.5, n_fraud)
    hour[idx] = rng.choice([1.5, 2.5, 3.5, 4.5], n_fraud) + rng.normal(0, 0.4, n_fraud)
    distance[idx] = rng.uniform(150, 900, n_fraud)
    txn_24h[idx] = rng.poisson(8, n_fraud) + 3
    return pd.DataFrame({
        "transaction_id": [f"TX{100000 + i}" for i in range(n)],
        "amount_usd": amount.round(2), "hour_of_day": hour.round(2),
        "distance_from_home_km": distance.round(1), "txns_last_24h": txn_24h,
        "is_fraud": fraud,
    })


def sensor_readings() -> pd.DataFrame:
    """Factory sensor data: four correlated readings; ~3% defective units drift out of spec."""
    n, n_bad = 1500, 45
    temp = rng.normal(72, 2.0, n)
    pressure = 30 + 0.35 * (temp - 72) + rng.normal(0, 0.6, n)
    vibration = np.abs(rng.normal(0.8, 0.15, n))
    thickness = 5.0 - 0.02 * (temp - 72) + rng.normal(0, 0.05, n)
    bad = np.zeros(n, dtype=int)
    idx = rng.choice(n, n_bad, replace=False)
    bad[idx] = 1
    temp[idx] += rng.choice([-1, 1], n_bad) * rng.uniform(5, 9, n_bad)
    pressure[idx] += rng.normal(0, 3.5, n_bad)
    vibration[idx] *= rng.uniform(2, 3.5, n_bad)
    thickness[idx] += rng.normal(0, 0.35, n_bad)
    return pd.DataFrame({"temperature_c": temp.round(2), "pressure_kpa": pressure.round(2),
                         "vibration_mm_s": vibration.round(3), "thickness_mm": thickness.round(3),
                         "defective": bad})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, frame in {"clusters_2d": clusters_2d(), "card_transactions": card_transactions(),
                        "sensor_readings": sensor_readings()}.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(frame)} rows")
