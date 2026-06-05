import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from src.common.config import load_config


def process_data(
    config_path: str = "config/config.yaml",
    raw_path: str | None = None,
    train_path: str | None = None,
    test_path: str | None = None,
) -> tuple[str, str]:
    config = load_config(config_path)

    raw_path = raw_path or config["data"]["raw_path"]
    train_path = train_path or config["data"]["train_path"]
    test_path = test_path or config["data"]["test_path"]
    test_size = config["data"]["test_size"]
    seed = config["project"]["seed"]
    target_column = config["data"]["target_column"]

    df = pd.read_csv(raw_path)

    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column} not found")

    if df.isnull().sum().sum() > 0:
        df = df.dropna()

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[target_column],
    )

    Path(train_path).parent.mkdir(parents=True, exist_ok=True)
    Path(test_path).parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--raw-path")
    parser.add_argument("--train-path")
    parser.add_argument("--test-path")
    args = parser.parse_args()

    process_data(
        config_path=args.config_path,
        raw_path=args.raw_path,
        train_path=args.train_path,
        test_path=args.test_path,
    )
