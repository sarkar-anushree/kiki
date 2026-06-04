import pandas as pd
from sklearn.model_selection import train_test_split
from src.common.config import load_config


def process_data(config_path: str = "config/config.yaml") -> tuple[str, str]:
    config = load_config(config_path)

    raw_path = config["data"]["raw_path"]
    train_path = config["data"]["train_path"]
    test_path = config["data"]["test_path"]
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

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


if __name__ == "__main__":
    process_data()