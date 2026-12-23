import pytest

from promotion.data import AUDIT_ONLY, FEATURES, TARGET, clean, split, validate


def test_clean_merges_label_variants(raw):
    df = clean(raw)
    assert set(df["gender"].dropna()) == {"m", "f"}
    assert "Bachelors" not in set(df["education"])
    assert df["recruitment_channel"].isna().any()
    assert "awards_won" in df


def test_clean_treats_impossible_rating_as_missing(raw):
    raw = raw.copy()
    raw.loc[5, "previous_year_rating"] = 5.8
    assert clean(raw)["previous_year_rating"].isna()[5]


def test_clean_leaves_input_alone(raw):
    before = raw.copy()
    clean(raw)
    assert raw.equals(before)


def test_protected_attributes_are_not_features():
    assert not set(AUDIT_ONLY) & set(FEATURES)


def test_split_is_disjoint_and_stratified(raw):
    train, test = split(clean(raw))
    assert not set(train["employee_id"]) & set(test["employee_id"])
    assert train[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.01)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("avg_training_score", 140, "avg_training_score"),
        ("length_of_service", -1, "length_of_service"),
        ("awards_won", 3, "awards_won"),
        ("employee_id", 1, "duplicate"),
    ],
)
def test_validate_rejects_bad_values(raw, column, value, message):
    df = clean(raw)
    df.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate(df, needs_target=True)


def test_validate_names_missing_columns(raw):
    with pytest.raises(ValueError, match="region"):
        validate(clean(raw).drop(columns="region"), needs_target=True)
