from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.model_train.train import train_model


def test_train_model_creates_random_forest_artifact(tmp_path):
    x_train_path = tmp_path / "X_train.csv"
    y_train_path = tmp_path / "y_train.csv"
    model_path = tmp_path / "model.pkl"

    pd.DataFrame(
        {
            "mean_radius": [1.0, 2.0, 3.0, 4.0],
            "mean_texture": [10.0, 20.0, 30.0, 40.0],
        }
    ).to_csv(x_train_path, index=False)
    pd.DataFrame({"target": [0, 0, 1, 1]}).to_csv(y_train_path, index=False)

    returned_model_path = train_model(
        x_train_path=str(x_train_path),
        y_train_path=str(y_train_path),
        model_path=str(model_path),
    )

    model = joblib.load(model_path)

    assert returned_model_path == str(model_path)
    assert Path(model_path).exists()
    assert isinstance(model, RandomForestClassifier)
