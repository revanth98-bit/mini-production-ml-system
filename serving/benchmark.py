"""Run 200 in-process requests through ASGI and export latency metrics."""
import json
from pathlib import Path
import time
import numpy as np
from fastapi.testclient import TestClient
from serving.app import app
from src.data_pipeline import split_data

ROOT = Path(__file__).resolve().parents[1]

def main():
    _, _, X_test, _, _, _ = split_data()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    samples = X_test.to_dict(orient="records")
    latencies = []
    for i in range(220):
        start = time.perf_counter()
        response = client.post("/predict", json={"features": samples[i % len(samples)]})
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert response.status_code == 200, response.text
        if i >= 20:
            latencies.append(elapsed_ms)
    result = {
        "requests_measured": len(latencies),
        "warmup_requests": 20,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "throughput_requests_per_second": float(len(latencies) / (sum(latencies) / 1000)),
        "method": "FastAPI TestClient in-process, sequential, no network",
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/latency.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
