import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.common.config import load_config


def train_model(config_path: str = "config/config.yaml") -> str:
    config = load_config(config_path)

    X_train = pd.read_csv(config["features"]["x_train_path"])
    y_train = pd.read_csv(config["features"]["y_train_path"]).values.ravel()

    model = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        random_state=config["model"]["random_state"],
    )

    model.fit(X_train, y_train)

    model_path = config["model"]["model_path"]
    joblib.dump(model, model_path)

    return model_path


if __name__ == "__main__":
    train_model()