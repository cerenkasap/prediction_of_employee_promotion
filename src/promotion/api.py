"""Prediction API. Start it with `uvicorn promotion.api:app`."""

import json
import os
from bisect import bisect_left
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from promotion.data import FEATURES
from promotion.drift import ALERT
from promotion.explain import contributions
from promotion.gate import MAX_BRIER, MIN_PR_AUC

STATIC = Path(__file__).parent / "static"

SCORED = Counter("promotion_employees_scored", "Employees scored")
SUGGESTED = Counter("promotion_reviews_suggested", "Employees suggested for review")
PROBABILITY = Histogram(
    "promotion_probability",
    "Predicted probabilities, to spot a shift in live scores",
    buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0],
)
LATENCY = Histogram("promotion_predict_seconds", "Time to score one request")


class Employee(BaseModel):
    # Unknown fields are rejected, so a caller who sends gender or age gets an error instead of
    # wrongly assuming that the model used it.
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "department": "Technology",
                "region": "region_2",
                "education": "Bachelor's",
                "recruitment_channel": "sourcing",
                "no_of_trainings": 1,
                "previous_year_rating": 5,
                "length_of_service": 4,
                "awards_won": 0,
                "avg_training_score": 88,
            }
        },
    )

    department: str
    region: str
    education: str | None = None
    recruitment_channel: str | None = None
    no_of_trainings: int = Field(ge=0)
    previous_year_rating: float | None = Field(default=None, ge=1, le=5)
    length_of_service: float = Field(ge=0)
    awards_won: int = Field(ge=0, le=1)
    avg_training_score: float = Field(ge=0, le=100)


class Prediction(BaseModel):
    probability: float
    suggest_review: bool


class Explanation(Prediction):
    average: float = Field(description="Average prediction, where the contributions start from")
    contributions: dict[str, float] = Field(description="Add up to probability minus average")
    percentile: int = Field(description="Share of past employees with a lower score")


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    app.state.bundle = joblib.load(path)
    # Written next to the model by training and by the drift check.
    app.state.reports = {
        name: json.loads(file.read_text())
        if (file := path.with_name(f"{name}.json")).exists()
        else None
        for name in ("metrics", "drift")
    }
    yield


app = FastAPI(
    title="Employee promotion API",
    description="Suggests employees for promotion review. A learning project: do not use it for "
    "real decisions about people. [Code and evaluation]"
    "(https://github.com/cerenkasap/prediction_of_employee_promotion)",
    lifespan=lifespan,
)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    bundle = request.app.state.bundle
    return {
        "status": "ok",
        "version": os.environ.get("MODEL_VERSION", "local"),
        "model": bundle["name"],
        "threshold": bundle["threshold"],
        "test_pr_auc": bundle["test_pr_auc"],
    }


@app.get("/model")
def model_card(request: Request) -> dict:
    """What the demo page shows about the live model: results, release limits, drift and choices."""
    bundle = request.app.state.bundle
    shares = {name: p["shares"] for name, p in bundle["profile"].items() if p["edges"] is None}
    return {
        "version": os.environ.get("MODEL_VERSION", "local"),
        "threshold": bundle["threshold"],
        "score_percentiles": bundle["score_percentiles"],
        "choices": {name: sorted(set(s) - {"missing"}) for name, s in shares.items()},
        "typical_scores": bundle["model"].named_steps["relative_score"].medians_,
        "limits": {"min_pr_auc": MIN_PR_AUC, "max_brier": MAX_BRIER, "max_psi": ALERT},
        **request.app.state.reports,
    }


@app.get("/metrics")
def metrics() -> Response:
    """Live metrics in the Prometheus format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def score(frame: pd.DataFrame, bundle: dict) -> list[Prediction]:
    probabilities = bundle["model"].predict_proba(frame)[:, 1]
    predictions = [
        Prediction(probability=p, suggest_review=p >= bundle["threshold"])
        for p in probabilities.tolist()
    ]
    SCORED.inc(len(predictions))
    SUGGESTED.inc(sum(p.suggest_review for p in predictions))
    for p in predictions:
        PROBABILITY.observe(p.probability)
    return predictions


def to_frame(employees: list[Employee]) -> pd.DataFrame:
    frame = pd.DataFrame([e.model_dump() for e in employees], columns=FEATURES)
    frame["previous_year_rating"] = frame["previous_year_rating"].astype(float)
    return frame


@app.post("/predict")
@LATENCY.time()
def predict(
    employees: Annotated[list[Employee], Field(min_length=1, max_length=1000)], request: Request
) -> list[Prediction]:
    return score(to_frame(employees), request.app.state.bundle)


@app.post("/explain")
def explain(employee: Employee, request: Request) -> Explanation:
    """Score one employee and show how much each fact moved the prediction."""
    bundle = request.app.state.bundle
    frame = to_frame([employee])
    [prediction] = score(frame, bundle)
    average, parts = contributions(bundle["model"], frame, bundle["background"])
    return Explanation(
        **prediction.model_dump(),
        average=average,
        contributions=parts,
        percentile=min(bisect_left(bundle["score_percentiles"], prediction.probability), 100),
    )
