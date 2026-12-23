"""Score a CSV of current employees and write a ranked review list."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from promotion.data import FEATURES, ID, load


def rank(employees: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    probability = bundle["model"].predict_proba(employees[FEATURES])[:, 1]
    result = pd.DataFrame(
        {
            ID: employees[ID].to_numpy(),
            "probability": probability,
            "suggest_review": probability >= bundle["threshold"],
        }
    )
    return result.sort_values("probability", ascending=False, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/employees_current.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--out", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()

    result = rank(load(args.data, needs_target=False), joblib.load(args.model))
    result.round({"probability": 4}).to_csv(args.out, index=False)
    flagged = int(result["suggest_review"].sum())
    print(f"{flagged} of {len(result)} employees suggested for review -> {args.out}")


if __name__ == "__main__":
    main()
