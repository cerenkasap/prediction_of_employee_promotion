"""Metrics that make sense when only 8.5% of employees are promoted."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def score(y_true, proba, threshold: float) -> dict[str, float]:
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    flagged = proba >= threshold
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "precision": float(precision_score(y_true, flagged, zero_division=0)),
        "recall": float(recall_score(y_true, flagged)),
        "f1": float(f1_score(y_true, flagged)),
        "accuracy": float((flagged == y_true).mean()),
        "flagged_rate": float(flagged.mean()),
    }


def bootstrap_interval(
    y_true, proba, metric=average_precision_score, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval from resampling the test set."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        values.append(metric(y_true[idx], proba[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def audit_groups(df: pd.DataFrame, y_true, proba, threshold: float) -> pd.DataFrame:
    """Compare outcomes across gender and age bands, which the model never sees."""
    frame = pd.DataFrame(
        {
            "gender": df["gender"].to_numpy(),
            "age_band": pd.cut(
                df["age"], [0, 29, 39, 49, 120], labels=["under 30", "30-39", "40-49", "50+"]
            )
            .astype(str)
            .to_numpy(),
            "promoted": np.asarray(y_true),
            "flagged": np.asarray(proba) >= threshold,
        }
    )
    rows = []
    for attribute in ["gender", "age_band"]:
        for group, part in frame.dropna(subset=[attribute]).groupby(attribute):
            hits = (part["promoted"] == 1) & part["flagged"]
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "employees": len(part),
                    "actual_rate": part["promoted"].mean(),
                    "flagged_rate": part["flagged"].mean(),
                    "recall": hits.sum() / max((part["promoted"] == 1).sum(), 1),
                    "precision": hits.sum() / max(part["flagged"].sum(), 1),
                }
            )
    table = pd.DataFrame(rows)
    # Ratio to the most-flagged group. Below 0.8 is the usual "four-fifths" warning line.
    table["impact_ratio"] = table["flagged_rate"] / table.groupby("attribute")[
        "flagged_rate"
    ].transform("max")
    return table
