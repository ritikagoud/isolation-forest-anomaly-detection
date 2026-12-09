"""Isolation Forest logic, independent of Flask so it can be tested and reused."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

MIN_ROWS = 10
NUMERIC_THRESHOLD = 0.9  # a column is numeric if >=90% of its non-empty cells parse as numbers


@dataclass(frozen=True)
class DetectionResult:
    scores: np.ndarray        # anomaly score per scored row, in (0, 1]; higher = more anomalous
    is_anomaly: np.ndarray    # boolean per scored row
    threshold: float          # rows with score above this are flagged


def parse_numeric_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Split a raw CSV frame into numeric columns (coerced, inf -> NaN) and ignored column names."""
    numeric, ignored = {}, []
    for column in raw.columns:
        converted = pd.to_numeric(raw[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_empty = raw[column].notna().sum()
        if non_empty and converted.notna().sum() / non_empty >= NUMERIC_THRESHOLD:
            numeric[str(column)] = converted
        else:
            ignored.append(str(column))
    return pd.DataFrame(numeric), ignored


def detect(X: np.ndarray, contamination: float | str, n_estimators: int,
           max_samples: int | str = "auto", seed: int = 42) -> DetectionResult:
    """Fit an Isolation Forest on X and score the same rows."""
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            max_samples=max_samples, random_state=seed)
    model.fit(X)
    # sklearn's score_samples is the negated anomaly score of the original paper; flip it back
    scores = -model.score_samples(X)
    return DetectionResult(scores=scores, is_anomaly=model.predict(X) == -1, threshold=float(-model.offset_))


def evaluate_against_truth(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Precision/recall/F1 when the user supplies a ground-truth column (any value > 0 = anomaly)."""
    truth = truth > 0
    return {
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "true_anomalies": int(truth.sum()),
    }
