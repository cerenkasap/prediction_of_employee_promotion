# Employee promotion model

[![CI](https://github.com/cerenkasap/prediction_of_employee_promotion/actions/workflows/ci.yml/badge.svg)](https://github.com/cerenkasap/prediction_of_employee_promotion/actions/workflows/ci.yml)

Ranks employees for promotion review from HR records. It includes a tested training pipeline, experiment tracking with MLflow, a fairness audit and a prediction API.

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
    H[(Employee history)] --> C[Clean, validate and split 80/20]
    C -->|80%| M
    C -->|20% held out| E

    M[Feature pipeline and 5-fold<br/>model search, logged to MLflow] --> T[Threshold from<br/>out-of-fold predictions]

    T --> E[Score once:<br/>metrics and fairness audit]
    T --> J[(model.joblib)]

    subgraph serving [Serving]
        A[FastAPI in Docker<br/>POST /predict]
        B[Batch ranking of<br/>current employees]
    end

    J --> A
    J --> B
```

- **Every step that learns from data is inside the pipeline.** Imputation, scaling, encoding and department medians are fitted on training folds only.
- **Training score is compared with the department.** The median is about 50 in HR and 85 in Analytics, so the same score means different things.
- **A missing rating is kept as a signal.** All 4,124 missing ratings belong to first-year employees.
- **There is no oversampling.** Gradient boosting works on the original class balance, and its probabilities stay [close to the observed rates](reports/figures/calibration.png). The threshold handles the imbalance.

| Model | Cross-validated PR-AUC |
|---|---:|
| Always predict the base rate | 0.085 |
| Logistic regression | 0.514 |
| Random forest | 0.550 |
| **Gradient boosting** | **0.552** |

Random forest is practically tied. I kept gradient boosting because it scored slightly higher.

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
uv run pytest
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Start the API and send it an employee:

```bash
uv run uvicorn promotion.api:app
curl localhost:8000/predict -H 'content-type: application/json' -d @tests/example_request.json
# [{"probability":0.6668376152581464,"suggest_review":true}]
```

Interactive docs are at `localhost:8000/docs`. To use Docker instead, run `docker build -t promotion .` and then `docker run -p 8000:8000 promotion`. The image trains the model while it builds.

## Limits

- The data has no dates, so I can't test on a later year. A random split may look better than real use would.
- The model learns who *was* promoted, including any bias in those decisions. It does not measure who deserved it.
- It is a learning project. A score like this should only suggest people for a human to review, never decide.

## Repository

| Path | Contents |
|---|---|
| `src/promotion/` | Data checks, features, training, evaluation, batch scoring and API |
| `scripts/` | The 2022 leak audit and the gender and age comparison |
| `reports/` | Metrics, group audit and figures written by the code |
| `tests/` | Unit and API tests |
| `legacy/` | The original 2022 notebooks, scripts and README |
