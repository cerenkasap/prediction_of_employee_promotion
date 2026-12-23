"""Load, clean, validate and split the employee data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ID = "employee_id"
TARGET = "is_promoted"

CATEGORICAL = ["department", "region", "education", "recruitment_channel"]
NUMERIC = [
    "no_of_trainings",
    "previous_year_rating",
    "length_of_service",
    "awards_won",
    "avg_training_score",
]
FEATURES = CATEGORICAL + NUMERIC

# Kept in the data for the fairness audit, never given to the model.
AUDIT_ONLY = ["gender", "age"]

MAX_RATING = 5
RANDOM_STATE = 42


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix known label problems. Learns nothing from the data, so it is safe before splitting."""
    df = raw.rename(columns={"awards_won?": "awards_won"})
    for col in df.columns.intersection([*CATEGORICAL, "gender"]):
        text = df[col].astype("object").where(df[col].notna(), "").astype(str).str.strip()
        df[col] = text.astype("object").where(text != "", None)
    df["education"] = df["education"].replace({"Bachelors": "Bachelor's"})
    if "gender" in df:
        df["gender"] = df["gender"].str.lower().str[0]
    # Ratings run from 1 to 5. One row says 5.8: treat it as unknown rather than guess.
    df["previous_year_rating"] = df["previous_year_rating"].where(
        df["previous_year_rating"].between(1, MAX_RATING)
    )
    return df


def validate(df: pd.DataFrame, *, needs_target: bool) -> None:
    """Fail loudly on data the model should never see."""
    required = [ID, *FEATURES] + ([TARGET] if needs_target else [])
    problems = []
    if missing := [c for c in required if c not in df]:
        raise ValueError(f"missing columns: {missing}")
    if df[ID].duplicated().any():
        problems.append("duplicate employee_id")
    if not df["avg_training_score"].between(0, 100).all():
        problems.append("avg_training_score outside 0-100")
    if (df["length_of_service"] < 0).any():
        problems.append("negative length_of_service")
    if not df["awards_won"].isin([0, 1]).all():
        problems.append("awards_won is not 0/1")
    if needs_target and not df[TARGET].isin([0, 1]).all():
        problems.append("is_promoted is not 0/1")
    if problems:
        raise ValueError("; ".join(problems))


def load(path: str | Path, *, needs_target: bool = True) -> pd.DataFrame:
    df = clean(pd.read_csv(path))
    validate(df, needs_target=needs_target)
    return df


def split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split. Everything that learns from data happens after this call."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=RANDOM_STATE)
