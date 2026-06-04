import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from src.common.config import load_config


def evaluate_model(config_path: str = "config/config.yaml") -> str:
    config = load_config(config_path)

    model = joblib.load(config["model"]["model_path"])
    X_test = pd.read_csv(config["features"]["x_test_path"])
    y_test = pd.read_csv(config["features"]["y_test_path"]).values.ravel()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    with open(config["evaluation"]["metrics_path"], "w") as file:
        json.dump(metrics, file, indent=4)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.savefig(config["evaluation"]["confusion_matrix_path"])

    return config["evaluation"]["metrics_path"]


if __name__ == "__main__":
    evaluate_model()