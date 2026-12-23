"""Compare new employee data with the training data, using the population stability index (PSI).

PSI measures how much a distribution moved. Common reading: below 0.1 is stable, 0.1 to 0.25 is
worth watching, above 0.25 is a significant shift.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from promotion.data import CATEGORICAL, FEATURES, load

WATCH, ALERT = 0.1, 0.25
SCORE = "predicted_probability"


def _shares(values: pd.Series, edges: list[float] | None) -> dict[str, float]:
    if edges is None:
        labels = values.astype(object).where(values.notna(), "missing").astype(str)
    else:
        bins = np.searchsorted(edges, values.astype(float), side="right")
        labels = pd.Series(np.where(values.isna(), "missing", bins.astype(str)))
    return {str(k): float(v) for k, v in labels.value_counts(normalize=True).items()}


def build_profile(train: pd.DataFrame, scores: np.ndarray) -> dict:
    """Summarise the training data in plain Python, so monitoring doesn't need the raw rows."""
    frame = train[FEATURES].assign(**{SCORE: scores})
    profile = {}
    for column in [*FEATURES, SCORE]:
        edges = None
        if column not in CATEGORICAL:
            quantiles = frame[column].dropna().quantile(np.linspace(0.1, 0.9, 9))
            edges = sorted({float(q) for q in quantiles})
        profile[column] = {"edges": edges, "shares": _shares(frame[column], edges)}
    return profile


def psi(expected: dict[str, float], actual: dict[str, float], floor: float = 1e-4) -> float:
    total = 0.0
    for key in expected.keys() | actual.keys():
        e, a = max(expected.get(key, 0), floor), max(actual.get(key, 0), floor)
        total += (a - e) * np.log(a / e)
    return float(total)


def check(employees: pd.DataFrame, bundle: dict) -> dict:
    scores = bundle["model"].predict_proba(employees[FEATURES])[:, 1]
    frame = employees[FEATURES].assign(**{SCORE: scores})
    values = {
        column: psi(ref["shares"], _shares(frame[column], ref["edges"]))
        for column, ref in bundle["profile"].items()
    }
    worst = max(values.values())
    return {
        "rows": len(employees),
        "status": "alert" if worst > ALERT else "watch" if worst > WATCH else "stable",
        "flagged_rate": round(float((scores >= bundle["threshold"]).mean()), 4),
        "psi": {k: round(v, 4) for k, v in sorted(values.items(), key=lambda kv: -kv[1])},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/employees_current.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    args = parser.parse_args()

    report = json.dumps(
        check(load(args.data, needs_target=False), joblib.load(args.model)), indent=2
    )
    print(report)
    if args.out:
        args.out.write_text(report + "\n")
    if json.loads(report)["status"] == "alert":
        raise SystemExit("Significant drift: review the data before trusting new scores.")


if __name__ == "__main__":
    main()
