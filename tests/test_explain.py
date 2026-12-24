import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from promotion.data import FEATURES, TARGET, clean
from promotion.explain import FACTS, contributions, sample_background
from promotion.features import make_model


@pytest.fixture(scope="module")
def setup(raw):
    df = clean(raw)
    model = make_model(LogisticRegression()).fit(df[FEATURES], df[TARGET])
    return model, df, sample_background(df)


def test_every_input_belongs_to_exactly_one_fact():
    assert sorted(column for members in FACTS.values() for column in members) == sorted(FEATURES)


def test_contributions_add_up_to_the_prediction(setup):
    model, df, background = setup
    for i in range(5):
        row = df[FEATURES].iloc[[i]]
        average, parts = contributions(model, row, background)
        assert average + sum(parts.values()) == pytest.approx(model.predict_proba(row)[0, 1])


def test_an_input_the_model_ignores_gets_zero(setup):
    _, df, background = setup

    class OnlyAwards:
        def predict_proba(self, X):
            p = X["awards_won"].to_numpy(dtype=float) * 0.6 + 0.1
            return np.column_stack([1 - p, p])

    row = df[FEATURES].head(1).assign(awards_won=1)
    average, parts = contributions(OnlyAwards(), row, background)
    assert parts.pop("awards_won") == pytest.approx(0.7 - average)
    assert list(parts.values()) == pytest.approx([0] * len(parts))


def test_a_high_score_raises_the_prediction(setup):
    model, df, background = setup
    row = df[FEATURES].head(1).assign(department="HR", avg_training_score=64.0)
    _, parts = contributions(model, row, background)
    assert parts["training_score"] > 0
