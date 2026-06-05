import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.common.config import load_config


def train_model(
    config_path: str = "config/config.yaml",
    x_train_path: str | None = None,
    y_train_path: str | None = None,
    model_path: str | None = None,
) -> str:
    config = load_config(config_path)

    X_train = pd.read_csv(x_train_path or config["features"]["x_train_path"])
    y_train = pd.read_csv(y_train_path or config["features"]["y_train_path"]).values.ravel()

    model = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        random_state=config["model"]["random_state"],
    )

    model.fit(X_train, y_train)

    model_path = model_path or config["model"]["model_path"]
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--x-train-path")
    parser.add_argument("--y-train-path")
    parser.add_argument("--model-path")
    args = parser.parse_args()

    train_model(
        config_path=args.config_path,
        x_train_path=args.x_train_path,
        y_train_path=args.y_train_path,
        model_path=args.model_path,
    )
