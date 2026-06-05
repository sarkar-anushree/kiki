import argparse
from pathlib import Path

import joblib
import pandas as pd
from src.common.config import load_config


def run_inference(
    config_path: str = "config/config.yaml",
    model_path: str | None = None,
    preprocessor_path: str | None = None,
    input_path: str | None = None,
    predictions_path: str | None = None,
) -> str:
    config = load_config(config_path)

    target_column = config["data"]["target_column"]

    model = joblib.load(model_path or config["model"]["model_path"])
    preprocessor = joblib.load(preprocessor_path or config["features"]["preprocessor_path"])

    input_df = pd.read_csv(input_path or config["data"]["test_path"])

    X = input_df.drop(columns=[target_column])
    X_scaled = preprocessor.transform(X)

    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)[:, 1]

    output_df = input_df.copy()
    output_df["prediction"] = predictions
    output_df["prediction_probability"] = probabilities

    predictions_path = predictions_path or config["inference"]["predictions_path"]
    Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(predictions_path, index=False)

    return predictions_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--model-path")
    parser.add_argument("--preprocessor-path")
    parser.add_argument("--input-path")
    parser.add_argument("--predictions-path")
    args = parser.parse_args()

    run_inference(
        config_path=args.config_path,
        model_path=args.model_path,
        preprocessor_path=args.preprocessor_path,
        input_path=args.input_path,
        predictions_path=args.predictions_path,
    )
