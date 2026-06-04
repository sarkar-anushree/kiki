from pathlib import Path
from src.model_train.train import train_model


def test_train_model_creates_artifact():
    model_path = train_model()
    assert Path(model_path).exists()