"""Explain one prediction with exact Shapley values.

Each contribution answers: how much does knowing this fact move the prediction away from the
average employee? With 8 facts there are only 256 combinations of known and unknown, so every one
is tried and no approximation is needed. Unknown facts are filled in from a sample of real
training employees. The contributions add up exactly to prediction minus average.
"""

from math import factorial

import numpy as np
import pandas as pd

from promotion.data import FEATURES, RANDOM_STATE

BACKGROUND_ROWS = 60

# A training score only means something next to its department (50 is typical in HR, 85 in
# Analytics), so the two count as one fact. Splitting them would credit HR itself for a high score.
FACTS = {"training_score": ["department", "avg_training_score"]} | {
    name: [name] for name in FEATURES if name not in ("department", "avg_training_score")
}


def sample_background(train: pd.DataFrame) -> list[dict]:
    """Plain Python rows, so the saved model loads without pyarrow."""
    rows = train[FEATURES].sample(min(BACKGROUND_ROWS, len(train)), random_state=RANDOM_STATE)
    return rows.astype(object).where(rows.notna(), None).to_dict("records")


def contributions(
    model, employee: pd.DataFrame, background: list[dict]
) -> tuple[float, dict[str, float]]:
    """Return the average prediction and each fact's contribution, in probability."""
    n, rows = len(FACTS), len(background)
    known = np.array([[mask >> i & 1 for i in range(n)] for mask in range(2**n)], dtype=bool)

    # One block of background rows per combination, with the known facts overwritten.
    reference = pd.DataFrame(background, columns=FEATURES)
    columns = {}
    for i, members in enumerate(FACTS.values()):
        for column in members:
            values = np.tile(reference[column].to_numpy(dtype=object), 2**n)
            values[np.repeat(known[:, i], rows)] = employee[column].iloc[0]
            columns[column] = values
    frame = pd.DataFrame(columns)[FEATURES].infer_objects()
    frame["previous_year_rating"] = frame["previous_year_rating"].astype(float)
    value = model.predict_proba(frame)[:, 1].reshape(2**n, rows).mean(axis=1)

    size = known.sum(axis=1)
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    result = {}
    for i, fact in enumerate(FACTS):
        without = np.flatnonzero(~known[:, i])
        gain = value[without | (1 << i)] - value[without]
        result[fact] = float(weight[size[without]] @ gain)
    return float(value[0]), result
