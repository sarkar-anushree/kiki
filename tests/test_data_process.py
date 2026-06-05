from pathlib import Path

import pandas as pd

from src.data_process.process_data import process_data


def test_process_data_creates_train_and_test_files_from_raw_data(tmp_path):
    raw_path = Path("data/raw/breast_cancer.csv")
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"

    assert raw_path.exists(), "Run `poetry run python -m src.data_fetch.fetch_data` first."

    process_data(
        raw_path=str(raw_path),
        train_path=str(train_path),
        test_path=str(test_path),
    )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert "target" in train_df.columns
    assert "target" in test_df.columns
    assert len(train_df) + len(test_df) == len(pd.read_csv(raw_path))
