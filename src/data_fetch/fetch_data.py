import pandas as pd
from sklearn.datasets import load_breast_cancer
from src.common.config import load_config


def fetch_data(config_path: str = "config/config.yaml") -> str:
    config = load_config(config_path)
    output_path = config["data"]["raw_path"]

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame

    df.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":
    fetch_data()