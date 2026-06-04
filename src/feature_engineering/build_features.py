import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.common.config import load_config


def build_features(config_path: str = "config/config.yaml") -> tuple[str, str, str, str]:
    config = load_config(config_path)

    target_column = config["data"]["target_column"]

    train_df = pd.read_csv(config["data"]["train_path"])
    test_df = pd.read_csv(config["data"]["test_path"])

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column]

    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    X_train_df.to_csv(config["features"]["x_train_path"], index=False)
    X_test_df.to_csv(config["features"]["x_test_path"], index=False)
    y_train.to_csv(config["features"]["y_train_path"], index=False)
    y_test.to_csv(config["features"]["y_test_path"], index=False)

    joblib.dump(scaler, config["features"]["preprocessor_path"])

    return (
        config["features"]["x_train_path"],
        config["features"]["x_test_path"],
        config["features"]["y_train_path"],
        config["features"]["y_test_path"],
    )


if __name__ == "__main__":
    build_features()