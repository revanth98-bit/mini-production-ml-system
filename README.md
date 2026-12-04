# Mini Production ML System — Binary Diagnostic Classification Demonstration

**Author:** A V Revanth Kumar · **Student ID:** 2025EM1100121

> Coursework demonstration using the publicly available Wisconsin Diagnostic Breast Cancer dataset bundled in scikit-learn. This model is **not clinically validated**, must **not** be used for patient care, and is not a substitute for professional medical assessment.

## Data and target

`sklearn.datasets.load_breast_cancer()` contains 569 rows of numerical measurements (30 predictors). We remap the original label so `1 = malignant` and `0 = benign`. We use stratified 60% train, 20% validation, 20% final test (seed 42). No external data download is required.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
pytest -q
python -m serving.benchmark
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

The `src.train` command generates local model artifacts under `artifacts/`. Run it before starting the API. Dependencies were pinned from the tested environment; platform-specific wheel availability may differ.

## API

- `GET /health` checks whether the fitted artifacts load.
- `POST /predict` accepts `{"features": {"mean radius": 17.99, "...": 0}}` with all 30 named numerical inputs. It returns predicted label, malignant probability, decision threshold, and model version.
- Missing/extra fields and invalid values return HTTP 422; unavailable model artifacts return 503.

Generate a valid example:

```bash
python -c 'import json;from src.data_pipeline import split_data;print(json.dumps({"features":split_data()[2].iloc[0].to_dict()}))' > sample.json
curl -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' --data @sample.json
```

## Leakage controls and evaluation

Imputation and scaling occur inside a scikit-learn Pipeline fitted on training only. Validation selects a decision threshold based on F1; the final test partition is not used for fitting or threshold selection. A class-prior DummyClassifier serves as the baseline. `src.evaluate` writes metrics and comparison charts.

**Measured held-out results** (114 test observations, 42 malignant):

| Model | Accuracy | Malignant precision | Malignant recall | F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Dummy prior | 0.6316 | 0 | 0 | 0 | 0.3684 |
| Weighted logistic regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9936 |

## Serving benchmark

`python -m serving.benchmark` sends 20 warmup and 200 measured sequential requests through FastAPI TestClient. Initial local results: p50=2.67 ms, p95=3.05 ms, p99=3.76 ms. This is an **in-process** measurement, not a networked production load test. Hardware and dependency changes can affect latency.

## Monitoring plan (proposal, not deployed)

- Operations: investigate rolling p95 >100 ms (5 min) and 5xx >1% (10 min); return HTTP 503 instead of fabricating a prediction.
- Inputs: daily missingness and value-range checks; weekly PSI for key input features (PSI >0.2 review; >0.3 investigate retraining after validating reference stability).
- Predictions: monitor score distributions and predicted-positive rate; a >10 percentage-point shift triggers investigation.
- Performance: when validated outcomes arrive, review malignant recall, average precision and calibration monthly; a >5 percentage-point recall decrease triggers investigation.
- Reliability: version artifacts and retain previous approved version for rollback. No silent benign fallback.

## Repository structure

`src/`: dataset, fitting, evaluation; `serving/`: FastAPI, request schemas, local latency script; `tests/`: API checks; `artifacts/`: generated model and metadata; `results/`: metrics; `figures/`: generated plots.

This small public research dataset is non-temporal and is not representative of operational patient screening. Do not use the model for clinical decisions.
