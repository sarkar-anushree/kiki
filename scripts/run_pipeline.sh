#!/bin/bash
set -e

echo "Running Data Fetch..."
poetry run python -m src.data_fetch.fetch_data

echo "Running Data Processing..."
poetry run python -m src.data_process.process_data

echo "Running Feature Engineering..."
poetry run python -m src.feature_engineering.build_features

echo "Running Model Training..."
poetry run python -m src.model_train.train

echo "Running Model Evaluation..."
poetry run python -m src.model_eval.evaluate

echo "Running Inference..."
poetry run python -m src.inference.predict

echo "Pipeline completed successfully."