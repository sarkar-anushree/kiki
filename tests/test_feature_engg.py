from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.feature_engineering.build_features import build_features


def test_build_features_creates_feature_target_and_preprocessor_files(tmp_path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    x_train_path = tmp_path / "features" / "X_train.csv"
    x_test_path = tmp_path / "features" / "X_test.csv"
    y_train_path = tmp_path / "features" / "y_train.csv"
    y_test_path = tmp_path / "features" / "y_test.csv"
    preprocessor_path = tmp_path / "models" / "preprocessor.pkl"

    pd.DataFrame(
        {
            "mean_radius": [1.0, 2.0, 3.0, 4.0],
            "mean_texture": [10.0, 20.0, 30.0, 40.0],
            "target": [0, 0, 1, 1],
        }
    ).to_csv(train_path, index=False)

    pd.DataFrame(
        {
            "mean_radius": [5.0, 6.0],
            "mean_texture": [50.0, 60.0],
            "target": [0, 1],
        }
    ).to_csv(test_path, index=False)

    returned_paths = build_features(
        train_path=str(train_path),
        test_path=str(test_path),
        x_train_path=str(x_train_path),
        x_test_path=str(x_test_path),
        y_train_path=str(y_train_path),
        y_test_path=str(y_test_path),
        preprocessor_path=str(preprocessor_path),
    )

    assert returned_paths == (
        str(x_train_path),
        str(x_test_path),
        str(y_train_path),
        str(y_test_path),
    )

    for path in (
        x_train_path,
        x_test_path,
        y_train_path,
        y_test_path,
        preprocessor_path,
    ):
        assert Path(path).exists()

    x_train = pd.read_csv(x_train_path)
    x_test = pd.read_csv(x_test_path)
    y_train = pd.read_csv(y_train_path)
    y_test = pd.read_csv(y_test_path)
    preprocessor = joblib.load(preprocessor_path)

    assert list(x_train.columns) == ["mean_radius", "mean_texture"]
    assert list(x_test.columns) == ["mean_radius", "mean_texture"]
    assert list(y_train.columns) == ["target"]
    assert list(y_test.columns) == ["target"]
    assert x_train.shape == (4, 2)
    assert x_test.shape == (2, 2)
    assert y_train.shape == (4, 1)
    assert y_test.shape == (2, 1)
    assert isinstance(preprocessor, StandardScaler)
