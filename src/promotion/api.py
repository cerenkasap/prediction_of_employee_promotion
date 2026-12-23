"""Prediction API. Start it with `uvicorn promotion.api:app`."""

import os
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from promotion.data import FEATURES


class Employee(BaseModel):
    # Unknown fields are rejected, so a caller who sends gender or age gets an error instead of
    # wrongly assuming that the model used it.
    model_config = ConfigDict(extra="forbid")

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


app = FastAPI(title="Employee promotion API", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    bundle = request.app.state.bundle
    return {
        "status": "ok",
        "model": bundle["name"],
        "threshold": bundle["threshold"],
        "test_pr_auc": bundle["test_pr_auc"],
    }


@app.post("/predict")
def predict(
    employees: Annotated[list[Employee], Field(min_length=1, max_length=1000)], request: Request
) -> list[Prediction]:
    bundle = request.app.state.bundle
    frame = pd.DataFrame([e.model_dump() for e in employees], columns=FEATURES)
    frame["previous_year_rating"] = frame["previous_year_rating"].astype(float)
    probabilities = bundle["model"].predict_proba(frame)[:, 1]
    return [
        Prediction(probability=p, suggest_review=p >= bundle["threshold"])
        for p in probabilities.tolist()
    ]
