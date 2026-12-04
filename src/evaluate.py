"""Compare strictly held-out test metrics and export figures."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix, PrecisionRecallDisplay
)
from src.data_pipeline import split_data

ROOT = Path(__file__).resolve().parents[1]

def metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y, prob)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel().tolist(),
    }

def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    _, _, X_test, _, _, y_test = split_data()
    model = joblib.load(ROOT / "artifacts/model.joblib")
    baseline = joblib.load(ROOT / "artifacts/baseline.joblib")
    meta = json.loads((ROOT / "artifacts/metadata.json").read_text())
    threshold = meta["threshold"]
    p = model.predict_proba(X_test)[:, 1]
    bp = baseline.predict_proba(X_test)[:, 1]
    result = {
        "weighted_logistic": metrics(y_test, (p >= threshold).astype(int), p),
        "dummy_prior": metrics(y_test, baseline.predict(X_test), bp),
        "threshold": threshold,
        "test_size": len(X_test),
        "positive_rate_test": float(y_test.mean()),
    }
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    PrecisionRecallDisplay.from_predictions(y_test, p, ax=ax, name="Weighted logistic")
    PrecisionRecallDisplay.from_predictions(y_test, bp, ax=ax, name="Dummy baseline")
    ax.set_title("Held-out test precision-recall curves")
    fig.tight_layout()
    fig.savefig(figdir / "pr_curve.png", dpi=170)
    plt.close(fig)
    cm = confusion_matrix(y_test, p >= threshold, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(figdir / "confusion.png", dpi=170)
    plt.close(fig)

if __name__ == "__main__":
    main()
