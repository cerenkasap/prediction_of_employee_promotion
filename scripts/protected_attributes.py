"""Measure what the model loses by never seeing gender or age (5-fold CV on training data)."""

import json
from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score

from promotion.data import CATEGORICAL, NUMERIC, RANDOM_STATE, TARGET, load, split
from promotion.features import make_model
from promotion.train import CANDIDATES

REPORTS = Path("reports")
VARIANTS = {
    "neither (used)": (CATEGORICAL, NUMERIC),
    "with gender": ([*CATEGORICAL, "gender"], NUMERIC),
    "with age": (CATEGORICAL, [*NUMERIC, "age"]),
    "with both": ([*CATEGORICAL, "gender"], [*NUMERIC, "age"]),
}


def main() -> None:
    train, _ = split(load("data/employees_history.csv"))
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    classifier = clone(CANDIDATES[metrics["model"]][0]).set_params(**metrics["params"])
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    result = {}
    for name, (categorical, numeric) in VARIANTS.items():
        model = make_model(classifier, categorical, numeric)
        folds = cross_val_score(
            model, train, train[TARGET], cv=cv, scoring="average_precision", n_jobs=-1
        )
        result[name] = {"cv_pr_auc": round(folds.mean(), 4), "std": round(folds.std(), 4)}
        print(name, result[name])
    (REPORTS / "protected_attributes.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
