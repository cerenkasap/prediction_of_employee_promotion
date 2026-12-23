import pickle

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from promotion.data import FEATURES, TARGET, clean, split
from promotion.evaluate import audit_groups, best_f1_threshold, bootstrap_interval, score
from promotion.features import RELATIVE_SCORE, DepartmentRelativeScore, make_model


@pytest.fixture(scope="module")
def fitted(raw):
    train, test = split(clean(raw))
    return make_model(LogisticRegression()).fit(train[FEATURES], train[TARGET]), train, test


def test_relative_score_uses_only_fitted_data(raw):
    train, test = split(clean(raw))
    step = DepartmentRelativeScore().fit(train)
    shifted = test.assign(avg_training_score=test["avg_training_score"] + 3)
    difference = step.transform(shifted)[RELATIVE_SCORE] - step.transform(test)[RELATIVE_SCORE]
    assert np.allclose(difference, 3)


def test_relative_score_handles_new_department(raw):
    df = clean(raw)
    step = DepartmentRelativeScore().fit(df)
    out = step.transform(df.head(1).assign(department="Brand new"))
    assert out[RELATIVE_SCORE].notna().all()


def test_model_learns_the_signal(fitted):
    model, _, test = fitted
    result = score(test[TARGET], model.predict_proba(test[FEATURES])[:, 1], 0.5)
    assert result["pr_auc"] > 1.5 * test[TARGET].mean()


def test_model_ignores_gender_and_age(fitted):
    model, _, test = fitted
    changed = test.assign(gender="f", age=59)
    assert np.array_equal(model.predict_proba(test), model.predict_proba(changed))


def test_model_accepts_unseen_and_missing_categories(fitted):
    model, _, test = fitted
    odd = test[FEATURES].head(2).assign(region="region_999", education=None)
    assert np.isfinite(model.predict_proba(odd)).all()


def test_threshold_separates_clean_scores():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) == pytest.approx(0.7)


def test_bootstrap_interval_contains_point_estimate(fitted):
    model, _, test = fitted
    proba = model.predict_proba(test[FEATURES])[:, 1]
    low, high = bootstrap_interval(test[TARGET], proba, n=200)
    assert low < score(test[TARGET], proba, 0.5)["pr_auc"] < high


def test_audit_compares_groups_to_the_most_flagged(fitted):
    model, _, test = fitted
    proba = model.predict_proba(test[FEATURES])[:, 1]
    table = audit_groups(test, test[TARGET], proba, 0.2)
    assert set(table["attribute"]) == {"gender", "age_band"}
    assert (table.groupby("attribute")["impact_ratio"].max() == 1).all()


def test_saved_model_loads_without_pyarrow(fitted):
    pytest.importorskip("pyarrow")  # pandas only stores text as pyarrow when it is installed
    assert b"pyarrow" not in pickle.dumps(fitted[0])
