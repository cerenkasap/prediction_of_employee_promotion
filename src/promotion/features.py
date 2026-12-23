"""Feature engineering that is fitted inside the pipeline, so each fold learns only from itself."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from promotion.data import CATEGORICAL, NUMERIC

RELATIVE_SCORE = "score_vs_department"


class DepartmentRelativeScore(TransformerMixin, BaseEstimator):
    """Add each employee's training score minus the median score of their department.

    Typical scores differ a lot by department (about 50 in HR, 85 in Analytics), so a raw 70 is
    outstanding in one and poor in another.
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Plain Python types: a saved pandas object can need pyarrow to load, and the API lacks it.
        self.medians_ = X.groupby("department")["avg_training_score"].median().to_dict()
        self.overall_median_ = float(X["avg_training_score"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        baseline = X["department"].map(self.medians_).astype(float).fillna(self.overall_median_)
        return X.assign(**{RELATIVE_SCORE: X["avg_training_score"] - baseline})


def fill_unknown(X: pd.DataFrame) -> pd.DataFrame:
    """Give missing categories one label, whether they arrive as None (JSON) or NaN (CSV)."""
    return X.astype(object).where(X.notna(), "unknown")


def make_model(classifier, categorical=CATEGORICAL, numeric=NUMERIC) -> Pipeline:
    """Raw employee columns in, promotion probability out. Columns not listed are dropped."""
    # A missing rating means a first-year employee, so the indicator column carries real signal.
    encode_numbers = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
    )
    encode_labels = make_pipeline(
        FunctionTransformer(fill_unknown),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
    )
    return Pipeline(
        [
            ("relative_score", DepartmentRelativeScore()),
            (
                "encode",
                ColumnTransformer(
                    [
                        ("num", encode_numbers, [*numeric, RELATIVE_SCORE]),
                        ("cat", encode_labels, list(categorical)),
                    ]
                ),
            ),
            ("classifier", classifier),
        ]
    )
