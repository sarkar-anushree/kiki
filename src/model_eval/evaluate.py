import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src.common.config import load_config


def evaluate_model(
    config_path: str = "config/config.yaml",
    model_path: str | None = None,
    x_test_path: str | None = None,
    y_test_path: str | None = None,
    metrics_path: str | None = None,
    confusion_matrix_path: str | None = None,
    roc_auc_output_path: str | None = None,
) -> str:
    config = load_config(config_path)

    model = joblib.load(model_path or config["model"]["model_path"])
    X_test = pd.read_csv(x_test_path or config["features"]["x_test_path"])
    y_test = pd.read_csv(y_test_path or config["features"]["y_test_path"]).values.ravel()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

    metrics_path = metrics_path or config["evaluation"]["metrics_path"]
    confusion_matrix_path = (
        confusion_matrix_path or config["evaluation"]["confusion_matrix_path"]
    )

    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(confusion_matrix_path).parent.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.savefig(confusion_matrix_path)
    plt.close()

    if roc_auc_output_path:
        Path(roc_auc_output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(roc_auc_output_path, "w") as file:
            file.write(str(metrics["roc_auc"]))

    return metrics_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--model-path")
    parser.add_argument("--x-test-path")
    parser.add_argument("--y-test-path")
    parser.add_argument("--metrics-path")
    parser.add_argument("--confusion-matrix-path")
    parser.add_argument("--roc-auc-output-path")
    args = parser.parse_args()

    evaluate_model(
        config_path=args.config_path,
        model_path=args.model_path,
        x_test_path=args.x_test_path,
        y_test_path=args.y_test_path,
        metrics_path=args.metrics_path,
        confusion_matrix_path=args.confusion_matrix_path,
        roc_auc_output_path=args.roc_auc_output_path,
    )
