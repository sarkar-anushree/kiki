import pandas as pd
from src.data_process.process_data import process_data


def test_target_column_exists():
    df = pd.read_csv("data/raw/breast_cancer.csv")
    assert "target" in df.columns