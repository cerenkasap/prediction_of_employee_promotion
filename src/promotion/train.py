"""Compare models with cross-validation, then score the winner once on held-out employees."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from promotion import plots
from promotion.data import FEATURES, RANDOM_STATE, TARGET, load, split
from promotion.drift import build_profile
from promotion.evaluate import audit_groups, best_f1_threshold, bootstrap_interval, score
from promotion.explain import sample_background
from promotion.features import make_model

CANDIDATES = {
    "baseline": (DummyClassifier(strategy="prior"), {}),
    "logistic_regression": (LogisticRegression(max_iter=2000), {"alpha": [0.1, 1.0, 10.0]}),
    "random_forest": (
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        {"min_samples_leaf": [3, 10]},
    ),
    "gradient_boosting": (
        HistGradientBoostingClassifier(
            learning_rate=0.05, early_stopping=False, random_state=RANDOM_STATE
        ),
        {
            "max_iter": [150, 300],
            "max_leaf_nodes": [7, 15, 31],
            "l2_regularization": [1.0, 10.0],
        },
    ),
}


def compare_models(train: pd.DataFrame, cv, quick: bool) -> dict[str, GridSearchCV]:
    searches = {}
    for name, (classifier, grid) in CANDIDATES.items():
        params = {f"classifier__{k}": v[:1] if quick else v for k, v in grid.items()}
        search = GridSearchCV(
            make_model(classifier), params, scoring="average_precision", cv=cv, n_jobs=-1
        )
        search.fit(train[FEATURES], train[TARGET])
        searches[name] = search
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("cv_pr_auc", search.best_score_)
            mlflow.log_metric(
                "cv_pr_auc_std", search.cv_results_["std_test_score"][search.best_index_]
            )
        print(f"{name:20s} cv PR-AUC {search.best_score_:.3f}")
    return searches


def run(data_path: Path, artifacts: Path, reports: Path, quick: bool = False) -> dict:
    train, test = split(load(data_path))
    cv = StratifiedKFold(3 if quick else 5, shuffle=True, random_state=RANDOM_STATE)

    mlflow.set_experiment("employee-promotion")
    with mlflow.start_run(run_name="quick" if quick else "full"):
        searches = compare_models(train, cv, quick)
        name = max(searches, key=lambda n: searches[n].best_score_)
        model = searches[name].best_estimator_

        # The threshold comes from out-of-fold training predictions, not from the test set.
        out_of_fold = cross_val_predict(
            model, train[FEATURES], train[TARGET], cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        threshold = best_f1_threshold(train[TARGET], out_of_fold)

        proba = model.predict_proba(test[FEATURES])[:, 1]
        test_scores = score(test[TARGET], proba, threshold)
        low, high = bootstrap_interval(test[TARGET], proba, n=200 if quick else 1000)
        audit = audit_groups(test, test[TARGET], proba, threshold)
        importance = permutation_importance(
            model,
            test[FEATURES],
            test[TARGET],
            scoring="average_precision",
            n_repeats=2 if quick else 10,
            random_state=RANDOM_STATE,
        )

        report = {
            "model": name,
            "params": {
                k.removeprefix("classifier__"): v for k, v in searches[name].best_params_.items()
            },
            "threshold": threshold,
            "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "rows": {"train": len(train), "test": len(test)},
            "promotion_rate": float(test[TARGET].mean()),
            "cv_pr_auc": {n: float(s.best_score_) for n, s in searches.items()},
            "test": test_scores,
            "test_pr_auc_95ci": [low, high],
            "lowest_impact_ratio": float(audit["impact_ratio"].min()),
            "importance": dict(
                sorted(
                    zip(FEATURES, importance.importances_mean.tolist(), strict=True),
                    key=lambda item: -item[1],
                )
            ),
        }

        artifacts.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "threshold": threshold,
                "name": name,
                "test_pr_auc": test_scores["pr_auc"],
                "sklearn_version": sklearn.__version__,
                "profile": build_profile(train, out_of_fold),
                "background": sample_background(train),
                "score_percentiles": np.percentile(out_of_fold, range(101)).tolist(),
            },
            artifacts / "model.joblib",
        )
        reports.mkdir(parents=True, exist_ok=True)
        # The copy beside the model lets the release gate judge exactly the model it ships with.
        for folder in (artifacts, reports):
            (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        audit.round(4).to_csv(reports / "group_audit.csv", index=False)
        plots.save_all(test[TARGET], proba, threshold, report["importance"], reports / "figures")

        mlflow.log_params({"selected_model": name, "data_sha256": report["data_sha256"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.log_artifacts(str(reports), artifact_path="reports")
        mlflow.log_artifact(str(artifacts / "model.joblib"))

    print(json.dumps(report, indent=2))
    print(audit.round(3).to_string(index=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/employees_history.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--quick", action="store_true", help="smaller search, for smoke tests")
    args = parser.parse_args()
    run(args.data, args.artifacts, args.reports, args.quick)


if __name__ == "__main__":
    main()
