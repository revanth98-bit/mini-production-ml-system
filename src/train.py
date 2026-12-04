"""Fit baseline and weighted model using train only; select threshold on validation."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, f1_score
from src.data_pipeline import split_data

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

def main():
    ART.mkdir(exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    val_prob = pipeline.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = np.array([
        f1_score(y_val, val_prob >= t, zero_division=0) for t in thresholds
    ])
    best = float(thresholds[int(np.argmax(scores))])
    joblib.dump(pipeline, ART / "model.joblib")
    (ART / "metadata.json").write_text(json.dumps({
        "features": list(X_train.columns), "threshold": best,
        "positive_class": "malignant", "seed": 42,
        "train": len(X_train), "validation": len(X_val), "test": len(X_test),
    }, indent=2))
    joblib.dump(baseline, ART / "baseline.joblib")
    print(json.dumps({
        "train": len(X_train), "validation": len(X_val), "test": len(X_test),
        "validation_selected_threshold": best,
        "validation_f1": float(scores.max()),
        "validation_average_precision": float(average_precision_score(y_val, val_prob)),
    }, indent=2))

if __name__ == "__main__":
    main()
