import copy

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from promotion.data import FEATURES, TARGET, clean, split
from promotion.drift import build_profile, check, psi
from promotion.features import make_model
from promotion.gate import failures

GOOD = {"test": {"pr_auc": 0.57, "brier": 0.05}, "lowest_impact_ratio": 0.67}


def changed(pr_auc=0.57, brier=0.05, ratio=0.67):
    metrics = copy.deepcopy(GOOD)
    metrics["test"] = {"pr_auc": pr_auc, "brier": brier}
    metrics["lowest_impact_ratio"] = ratio
    return metrics


def test_gate_passes_an_equal_or_first_model():
    assert failures(GOOD, None) == []
    assert failures(GOOD, GOOD) == []
    assert failures(changed(pr_auc=0.56), GOOD) == []


@pytest.mark.parametrize(
    ("candidate", "released", "reason"),
    [
        (changed(pr_auc=0.45), None, "below the minimum"),
        (changed(brier=0.09), None, "Brier"),
        (changed(pr_auc=0.54), GOOD, "PR-AUC fell"),
        (changed(ratio=0.5), GOOD, "impact ratio fell"),
    ],
)
def test_gate_blocks_a_worse_model(candidate, released, reason):
    problems = failures(candidate, released)
    assert len(problems) == 1
    assert reason in problems[0]


@pytest.fixture(scope="module")
def monitored(raw):
    train, new = split(clean(raw), test_size=0.5)
    model = make_model(LogisticRegression()).fit(train[FEATURES], train[TARGET])
    scores = model.predict_proba(train[FEATURES])[:, 1]
    return {"model": model, "threshold": 0.3, "profile": build_profile(train, scores)}, train, new


def test_psi_is_zero_for_the_same_data(monitored):
    bundle, train, _ = monitored
    assert max(check(train, bundle)["psi"].values()) == pytest.approx(0, abs=1e-9)


def test_similar_data_does_not_alert(monitored):
    bundle, _, new = monitored
    assert check(new, bundle)["status"] != "alert"


@pytest.mark.parametrize(
    ("column", "value"),
    [("avg_training_score", 99.0), ("department", "Brand new"), ("previous_year_rating", np.nan)],
)
def test_shifted_column_alerts(monitored, column, value):
    bundle, _, new = monitored
    report = check(new.assign(**{column: value}), bundle)
    assert report["status"] == "alert"
    assert report["psi"][column] > 0.25


def test_psi_handles_categories_missing_on_one_side():
    assert np.isfinite(psi({"a": 1.0}, {"b": 1.0}))
