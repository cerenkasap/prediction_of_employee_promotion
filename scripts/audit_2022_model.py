"""Show how the 2022 version reached 89% accuracy, and what it scores without the leak.

Both runs use the 2022 classifier settings and SMOTE. Only the order of steps changes:
  leaky:  oversample everything, then split (the 2022 code)
  honest: split, then oversample the training part only
"""

import json
from pathlib import Path

from imblearn.over_sampling import SMOTE
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from promotion.data import CATEGORICAL, NUMERIC, RANDOM_STATE, TARGET, load, split
from promotion.evaluate import score

OUT = Path("reports/audit_2022.json")


def encoder():
    """The 2022 features, including gender and age."""
    return make_column_transformer(
        (make_pipeline(SimpleImputer(), StandardScaler()), [*NUMERIC, "age"]),
        (
            make_pipeline(
                SimpleImputer(missing_values=None, strategy="most_frequent"),
                OneHotEncoder(drop="first", sparse_output=False),
            ),
            [*CATEGORICAL, "gender"],
        ),
    )


def tree():
    return DecisionTreeClassifier(max_depth=20, min_samples_leaf=5, random_state=RANDOM_STATE)


def main() -> None:
    df = load("data/employees_history.csv")
    smote = SMOTE(random_state=RANDOM_STATE)

    X, y = smote.fit_resample(encoder().fit_transform(df), df[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    leaky = score(y_test, tree().fit(X_train, y_train).predict_proba(X_test)[:, 1], 0.5)

    train, test = split(df)
    enc = encoder().fit(train)
    X_train, y_train = smote.fit_resample(enc.transform(train), train[TARGET])
    model = tree().fit(X_train, y_train)
    honest = score(test[TARGET], model.predict_proba(enc.transform(test))[:, 1], 0.5)

    result = {
        "leaky": leaky,
        "honest": honest,
        "accuracy_if_nobody_is_promoted": float(1 - test[TARGET].mean()),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
