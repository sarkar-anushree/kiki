import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.common.config import load_config


def build_features(
    config_path: str = "config/config.yaml",
    train_path: str | None = None,
    test_path: str | None = None,
    x_train_path: str | None = None,
    x_test_path: str | None = None,
    y_train_path: str | None = None,
    y_test_path: str | None = None,
    preprocessor_path: str | None = None,
) -> tuple[str, str, str, str]:
    config = load_config(config_path)

    target_column = config["data"]["target_column"]

    train_df = pd.read_csv(train_path or config["data"]["train_path"])
    test_df = pd.read_csv(test_path or config["data"]["test_path"])

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]

    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    x_train_path = x_train_path or config["features"]["x_train_path"]
    x_test_path = x_test_path or config["features"]["x_test_path"]
    y_train_path = y_train_path or config["features"]["y_train_path"]
    y_test_path = y_test_path or config["features"]["y_test_path"]
    preprocessor_path = preprocessor_path or config["features"]["preprocessor_path"]

    for path in (
        x_train_path,
        x_test_path,
        y_train_path,
        y_test_path,
        preprocessor_path,
    ):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    X_train_df.to_csv(x_train_path, index=False)
    X_test_df.to_csv(x_test_path, index=False)
    y_train.to_csv(y_train_path, index=False)
    y_test.to_csv(y_test_path, index=False)

    joblib.dump(scaler, preprocessor_path)

    return (
        x_train_path,
        x_test_path,
        y_train_path,
        y_test_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--train-path")
    parser.add_argument("--test-path")
    parser.add_argument("--x-train-path")
    parser.add_argument("--x-test-path")
    parser.add_argument("--y-train-path")
    parser.add_argument("--y-test-path")
    parser.add_argument("--preprocessor-path")
    args = parser.parse_args()

    build_features(
        config_path=args.config_path,
        train_path=args.train_path,
        test_path=args.test_path,
        x_train_path=args.x_train_path,
        x_test_path=args.x_test_path,
        y_train_path=args.y_train_path,
        y_test_path=args.y_test_path,
        preprocessor_path=args.preprocessor_path,
    )
