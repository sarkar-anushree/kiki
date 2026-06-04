import joblib
import pandas as pd
from src.common.config import load_config


def run_inference(config_path: str = "config/config.yaml") -> str:
    config = load_config(config_path)

    target_column = config["data"]["target_column"]

    model = joblib.load(config["model"]["model_path"])
    preprocessor = joblib.load(config["features"]["preprocessor_path"])

    input_df = pd.read_csv(config["data"]["test_path"])

    X = input_df.drop(columns=[target_column])
    X_scaled = preprocessor.transform(X)

    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)[:, 1]

    output_df = input_df.copy()
    output_df["prediction"] = predictions
    output_df["prediction_probability"] = probabilities

    predictions_path = config["inference"]["predictions_path"]
    output_df.to_csv(predictions_path, index=False)

    return predictions_path


if __name__ == "__main__":
    run_inference()