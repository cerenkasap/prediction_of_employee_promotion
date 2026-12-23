"""Prediction API. Start it with `uvicorn promotion.api:app`."""

import os
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from promotion.data import FEATURES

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = joblib.load(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    yield


app = FastAPI(
    title="Employee promotion API",
    description="Suggests employees for promotion review. A learning project: do not use it for "
    "real decisions about people. [Code and evaluation]"
    "(https://github.com/cerenkasap/prediction_of_employee_promotion)",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/docs")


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


@app.get("/metrics")
def metrics() -> Response:
    """Live metrics in the Prometheus format."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
@LATENCY.time()
def predict(
    employees: Annotated[list[Employee], Field(min_length=1, max_length=1000)], request: Request
) -> list[Prediction]:
    bundle = request.app.state.bundle
    frame = pd.DataFrame([e.model_dump() for e in employees], columns=FEATURES)
    frame["previous_year_rating"] = frame["previous_year_rating"].astype(float)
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
