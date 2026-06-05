import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from src.common.config import load_config


def fetch_data(
    config_path: str = "config/config.yaml",
    output_path: str | None = None,
) -> str:
    config = load_config(config_path)
    output_path = output_path or config["data"]["raw_path"]

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--output-path")
    args = parser.parse_args()

    fetch_data(config_path=args.config_path, output_path=args.output_path)
