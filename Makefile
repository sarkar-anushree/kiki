install:
    poetry install

format:
    poetry run black src tests

lint:
    poetry run ruff check src tests

test:
    poetry run pytest tests

run:
    bash scripts/run_pipeline.sh

clean:
    rm -rf data/raw/*.csv data/interim/*.csv data/features/*.csv
    rm -rf artifacts/models/*.pkl artifacts/metrics/*.json artifacts/plots/*.png artifacts/predictions/*.csv

docker-build:
    docker build -t mlops-poetry-ml:latest .

docker-run:
    docker run --rm mlops-poetry-ml:latest


pipeline-run:
	pipeline-compile


	pipeline-deploy


