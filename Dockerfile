FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV POETRY_VERSION=1.7.1

RUN apt-get update && apt-get install -y curl build-essential && rm -rf /var/lib/apt/lists/*

RUN pip install poetry==$POETRY_VERSION

COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-ansi

COPY . .

RUN mkdir -p data/raw data/interim data/processed data/features \
    artifacts/models artifacts/metrics artifacts/plots artifacts/predictions

CMD ["bash", "scripts/run_pipeline.sh"]