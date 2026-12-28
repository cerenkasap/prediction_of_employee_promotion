import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from promotion.api import app
from promotion.data import FEATURES, TARGET, clean
from promotion.drift import build_profile
from promotion.explain import sample_background
from promotion.features import make_model
from promotion.predict import rank

EMPLOYEE = {
    "department": "HR",
    "region": "region_1",
    "education": "Bachelor's",
    "recruitment_channel": "other",
    "no_of_trainings": 1,
    "previous_year_rating": 4,
    "length_of_service": 3,
    "awards_won": 0,
    "avg_training_score": 62,
}


@pytest.fixture(scope="module")
def bundle(raw):
    df = clean(raw)
    model = make_model(LogisticRegression()).fit(df[FEATURES], df[TARGET])
    scores = model.predict_proba(df[FEATURES])[:, 1]
    return {
        "model": model,
        "threshold": 0.3,
        "name": "test-model",
        "test_pr_auc": 0.5,
        "profile": build_profile(df, scores),
        "background": sample_background(df),
        "score_percentiles": np.percentile(scores, range(101)).tolist(),
    }


@pytest.fixture(scope="module")
def client(bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(bundle, path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_PATH", str(path))
        with TestClient(app) as client:
            yield client


def test_health_reports_the_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "test-model"


def test_predict_scores_every_employee(client):
    better = EMPLOYEE | {"avg_training_score": 64}
    first_year = EMPLOYEE | {"previous_year_rating": None, "length_of_service": 1}
    response = client.post("/predict", json=[EMPLOYEE, better, first_year])
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 3
    assert body[1]["probability"] > body[0]["probability"]
    assert all(p["suggest_review"] == (p["probability"] >= 0.3) for p in body)


def test_api_and_batch_agree(client, bundle, raw):
    df = clean(raw).head(20)
    batch = rank(df, bundle).set_index("employee_id")["probability"]
    rows = df[FEATURES].astype(object).where(df[FEATURES].notna(), None).to_dict("records")
    online = [p["probability"] for p in client.post("/predict", json=rows).json()]
    assert online == pytest.approx(batch.loc[df["employee_id"]].tolist())


@pytest.mark.parametrize(
    "change",
    [{"gender": "f"}, {"age": 40}, {"avg_training_score": 120}, {"previous_year_rating": 7}],
)
def test_predict_rejects_invalid_input(client, change):
    assert client.post("/predict", json=[EMPLOYEE | change]).status_code == 422


def test_predict_rejects_empty_batch(client):
    assert client.post("/predict", json=[]).status_code == 422


def test_metrics_count_scored_employees(client):
    def scored():
        lines = client.get("/metrics").text.splitlines()
        return next(
            float(x.split()[1]) for x in lines if x.startswith("promotion_employees_scored_total")
        )

    before = scored()
    client.post("/predict", json=[EMPLOYEE, EMPLOYEE])
    assert scored() == before + 2


def test_demo_page_and_its_files_are_served(client):
    page = client.get("/").text
    assert "Who gets a promotion review?" in page
    for path in ("/static/demo.css", "/static/demo.js"):
        assert path in page
        assert client.get(path).status_code == 200


def test_explain_agrees_with_predict(client):
    explained = client.post("/explain", json=EMPLOYEE).json()
    [predicted] = client.post("/predict", json=[EMPLOYEE]).json()
    assert explained["probability"] == pytest.approx(predicted["probability"])
    total = explained["average"] + sum(explained["contributions"].values())
    assert total == pytest.approx(explained["probability"])
    assert 0 <= explained["percentile"] <= 100


def test_model_card_works_without_report_files(client):
    card = client.get("/model").json()
    assert card["choices"]["department"] == ["Analytics", "HR"]
    assert card["metrics"] is None
