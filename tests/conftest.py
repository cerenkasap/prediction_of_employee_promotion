import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    """Small synthetic data in the raw CSV layout, with a learnable signal."""
    rng = np.random.default_rng(0)
    n = 600
    department = rng.choice(["HR", "Analytics"], n)
    relative = rng.normal(0, 5, n)
    service = rng.integers(1, 12, n).astype(float)
    rating = np.where(service == 1, np.nan, rng.integers(1, 6, n))
    odds = -2.5 + 0.35 * relative
    return pd.DataFrame(
        {
            "employee_id": np.arange(n),
            "department": department,
            "region": rng.choice(["region_1", "region_2"], n),
            "education": rng.choice(["Bachelor's", "Bachelors", "Master's & above", None], n),
            "gender": rng.choice(["m", "f", "FEMALE", "male", " "], n),
            "recruitment_channel": rng.choice(["sourcing", "other", " "], n),
            "no_of_trainings": rng.integers(1, 4, n),
            "age": rng.integers(21, 60, n),
            "previous_year_rating": rating,
            "length_of_service": service,
            "awards_won?": rng.integers(0, 2, n),
            "avg_training_score": np.where(department == "HR", 50, 85) + relative.clip(-14, 14),
            "is_promoted": (rng.random(n) < 1 / (1 + np.exp(-odds))).astype(int),
        }
    )
