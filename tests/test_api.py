from fastapi.testclient import TestClient
from src.data_pipeline import split_data
from serving.app import app

client = TestClient(app)

def test_health():
    assert client.get("/health").status_code == 200

def test_valid_predict():
    _, _, X, _, _, _ = split_data()
    resp = client.post("/predict", json={"features": X.iloc[0].to_dict()})
    assert resp.status_code == 200
    assert 0 <= resp.json()["malignant_probability"] <= 1

def test_missing_feature():
    _, _, X, _, _, _ = split_data()
    row = X.iloc[0].to_dict()
    row.pop(next(iter(row)))
    assert client.post("/predict", json={"features": row}).status_code == 422

def test_unexpected_feature():
    _, _, X, _, _, _ = split_data()
    row = X.iloc[0].to_dict()
    row["unknown"] = 3
    assert client.post("/predict", json={"features": row}).status_code == 422

def test_negative_value():
    _, _, X, _, _, _ = split_data()
    row = X.iloc[0].to_dict()
    row[next(iter(row))] = -100
    assert client.post("/predict", json={"features": row}).status_code == 422
