# Employee promotion model

[![CI](https://github.com/cerenkasap/prediction_of_employee_promotion/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenkasap/prediction_of_employee_promotion/actions/workflows/ci.yml)

Ranks employees for promotion review from HR records. It includes a tested training pipeline, experiment tracking with MLflow, a fairness audit, a prediction API and an automated release process with quality gates and drift checks.

**[Try the live demo](https://promotion.cerenkasap.ca):** describe an employee, then see the model's answer and what drove it. There is also an [API](https://promotion.cerenkasap.ca/docs).

[![The demo page: an employee form next to the model's answer and the facts that drove it](docs/demo.png)](https://promotion.cerenkasap.ca)

This is a rebuild of my 2022 project. The first version reported 89% accuracy, but it had a data leak and used a metric that hid the problem. This version finds the leak, measures its effect and fixes it.

## Results

Only 8.5% of employees are promoted, so a model that says "nobody" is already 91.5% accurate. I use precision, recall and PR-AUC instead of accuracy.

Both models below are scored on the same 10,962 held-out employees:

| | 2022 model, leak removed | This version |
|---|---:|---:|
| Precision (flagged employees who were promoted) | 35% | **83%** |
| Recall (promoted employees who were flagged) | 36% | **39%** |
| PR-AUC (picking at random scores 0.085) | 0.31 | **0.57** |

The 95% bootstrap interval for the new PR-AUC is 0.54 to 0.60.

![Precision and recall curve](reports/figures/precision_recall.png)

The model is reliable about a clear group of strong candidates and misses about 6 in 10 promotions. The available columns do not explain those cases well.

## What was wrong in 2022

The old code used SMOTE to create synthetic promoted employees, and split the data into training and test sets afterwards. Synthetic copies of the same people ended up on both sides, and half of the test set was "promoted" instead of 8.5%.

[`scripts/audit_2022_model.py`](scripts/audit_2022_model.py) reruns the 2022 settings both ways:

| Order of steps | Precision | Recall | Accuracy |
|---|---:|---:|---:|
| Oversample, then split (2022) | 93% | 85% | 89.6% |
| Split, then oversample the training part | 35% | 36% | 88.8% |

Accuracy barely moves, which is why the problem was easy to miss. The effect in use was large: the 2022 model predicted 13,902 promotions among 23,490 current employees (59%). This version suggests 868 (3.7%) for review.

## How it works

```mermaid
flowchart TB
    P([Data or code changes on main]) --> C[Clean, validate and split 80/20]
    C -->|80%| M[Feature pipeline and 5-fold<br/>model search, logged to MLflow]
    M --> T[Threshold from<br/>out-of-fold predictions]
    C -->|20% held out| E[Score once:<br/>metrics and fairness audit]
    T --> E
    E --> G{Quality gate}
    G -->|worse| X[Stop: keep the<br/>released model]
    G -->|passes| V[(Versioned release:<br/>model, metrics, image)]
    V -.->|metrics to beat| G
    V --> A[FastAPI in Docker:<br/>demo page and API]
    V --> B[Batch ranking]
    A --> L[Live metrics<br/>GET /metrics]
    B --> D[Drift check against<br/>training data]
```

- **Every step that learns from data is inside the pipeline.** Imputation, scaling, encoding and department medians are fitted on training folds only.
- **Training score is compared with the department.** The median is about 50 in HR and 85 in Analytics, so the same score means different things.
- **A missing rating is kept as a signal.** All 4,124 missing ratings belong to first-year employees.
- **There is no oversampling.** Gradient boosting works on the original class balance, and its probabilities stay [close to the observed rates](reports/figures/calibration.png). The threshold handles the imbalance.
- **Each answer is explained with exact Shapley values.** [`explain.py`](src/promotion/explain.py) measures how much each fact moves the prediction away from the average of 60 past employees. With 8 facts there are only 256 combinations, so it tries them all instead of estimating. Department and training score count as one fact, because a score only means something next to its department.

| Model | Cross-validated PR-AUC |
|---|---:|
| Always predict the base rate | 0.085 |
| Logistic regression | 0.514 |
| Random forest | 0.550 |
| **Gradient boosting** | **0.552** |

Random forest is practically tied. I kept gradient boosting because it scored slightly higher.

## MLOps

| Need | How it works here |
|---|---|
| Retraining | [`release-model.yml`](.github/workflows/release-model.yml) retrains when data, code or dependencies change on `main`, or on request |
| Quality gate | [`gate.py`](src/promotion/gate.py) stops the release if PR-AUC or calibration misses a fixed limit, or if PR-AUC or the lowest group ratio falls clearly below the released model |
| Versioning | Each [release](https://github.com/cerenkasap/prediction_of_employee_promotion/releases) holds the model, its metrics, its drift report and the hash of its training data, with a matching Docker image |
| Rollback | Run the image of an earlier version. `GET /health` shows which version is live |
| Data drift | [`drift.py`](src/promotion/drift.py) compares new data and scores with the training data and exits with an error on a significant shift |
| Live monitoring | `GET /metrics` reports request times, scores and review suggestions in the Prometheus format |

Pull requests run the same build, gate and drift check, so a worse model is caught before it is merged.

The current employees show no drift: the largest [PSI](reports/drift.json) is 0.003, where 0.1 is the usual level to start watching.

**Choices and limits**

- GitHub Releases acts as the model registry because it needs no server. A team would more likely run a shared MLflow server.
- The gate compares each model's score on its own held-out set. If the data changes, the two sets differ, so small differences mean little. The gate allows for this with a tolerance of 0.02 PR-AUC.
- The API only exposes metrics, and the deploy script blocks them from the internet. Nothing collects them or sends alerts yet.

## Fairness

The model never sees gender or age, and the API rejects requests that include them. Leaving both out costs 0.004 PR-AUC in cross-validation, which is less than the variation between folds.

Leaving a column out does not guarantee equal outcomes, so the audit compares groups on the held-out employees:

| Group | Employees | Actually promoted | Flagged | Ratio to most-flagged group |
|---|---:|---:|---:|---:|
| Women | 3,183 | 9.6% | 4.4% | 1.00 |
| Men | 7,778 | 8.1% | 3.8% | 0.85 |
| Under 30 | 2,866 | 8.2% | 4.0% | 0.97 |
| 30-39 | 5,647 | 9.1% | 4.1% | 1.00 |
| 40-49 | 1,796 | 8.0% | 3.6% | 0.87 |
| **50+** | 653 | 6.6% | 2.8% | **0.67** |

Employees aged 50 and over fall below the common 0.8 warning line. They were also promoted less often in the historical data, and the group is small, so this needs investigation before any real use.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras
uv run python -m promotion.train      # about 90 seconds on 4 cores
uv run python -m promotion.predict    # ranks data/employees_current.csv
uv run python -m promotion.drift      # compares it with the training data
uv run python -m promotion.gate       # checks the model against the release limits
uv run pytest
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Start the API and send it an employee:

```bash
uv run uvicorn promotion.api:app
curl localhost:8000/predict -H 'content-type: application/json' -d @tests/example_request.json
# [{"probability":0.6668376152581464,"suggest_review":true}]
```

The demo page is at `localhost:8000` and the API docs are at `localhost:8000/docs`. To use Docker instead, run `docker build -t promotion .` and then `docker run -p 8000:8000 promotion`. The image trains the model while it builds.

The live API runs on a small cloud server. To put a new release online, run [`deploy/deploy.sh`](deploy/deploy.sh) on a server that already runs [Book Finder](https://github.com/cerenkasap/book-finder). It shares that server's HTTPS proxy and can deploy an older version to roll back.

## Data

The data comes from Kaggle: 54,808 past employees with a promotion result, and 23,490 current employees without one. Several copies of this dataset exist there. [This one](https://www.kaggle.com/muhammadimran112233/employees-evaluation-for-promotion) appears to match, based on a [published analysis](https://rstudio-pubs-static.s3.amazonaws.com/823013_f17bfacebea440259b61cc19597ee29a.html) with the same columns and number of past employees.

The license in this repository covers the code, not the data.

## Limits

- The data has no dates, so I can't test on a later year. A random split may look better than real use would.
- The model learns who *was* promoted, including any bias in those decisions. It does not measure who deserved it.
- It is a learning project. A score like this should only suggest people for a human to review, never decide.

## Repository

| Path | Contents |
|---|---|
| `src/promotion/` | Data checks, features, training, evaluation, release gate, drift check, batch scoring, explanations, API and demo page |
| `scripts/` | The 2022 leak audit, the gender and age comparison, and the image build and check |
| `deploy/` | Runs a released image on the server |
| `reports/` | Metrics, group audit, drift report and figures written by the code |
| `tests/` | Unit and API tests |
| `legacy/` | The original 2022 notebooks, scripts and README |
