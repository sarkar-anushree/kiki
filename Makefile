.PHONY: install format lint test local-run clean docker-build docker-run docker-auth docker-push pipeline-compile pipeline-deploy pipeline-run gcp-all

PROJECT_ID ?= project-6bd88953-8b4e-477c-a1f
REGION ?= asia-south1
BUCKET_NAME ?= mlops-poetry
ARTIFACT_REGISTRY_REPO ?= mlops
IMAGE_NAME ?= mlops-poetry-ml
IMAGE_TAG ?= v2
PLATFORM ?= linux/amd64
PIPELINE_NAME ?= mlops-pipeline
PIPELINE_PACKAGE ?= mlops_pipeline.yaml
CONFIG_PATH ?= config/config.yaml
MIN_ROC_AUC ?= 0.9

IMAGE_URI := $(REGION)-docker.pkg.dev/$(PROJECT_ID)/$(ARTIFACT_REGISTRY_REPO)/$(IMAGE_NAME):$(IMAGE_TAG)
PIPELINE_ROOT := gs://$(BUCKET_NAME)/pipeline-root
PIPELINE_TEMPLATE_GCS := gs://$(BUCKET_NAME)/pipelines/$(PIPELINE_PACKAGE)

install:
	poetry install

format:
	poetry run black src tests pipelines scripts

lint:
	poetry run ruff check src tests pipelines scripts

test:
	poetry run pytest tests

local-run:
	bash scripts/run_pipeline.sh

clean:
	rm -rf data/raw/*.csv data/interim/*.csv data/features/*.csv
	rm -rf artifacts/models/*.pkl artifacts/metrics/*.json artifacts/plots/*.png artifacts/predictions/*.csv

docker-auth:
	gcloud auth configure-docker $(REGION)-docker.pkg.dev

docker-build:
	docker buildx build --platform $(PLATFORM) -t $(IMAGE_URI) --load .

docker-run:
	docker run --rm -e PIPELINE_IMAGE_URI=$(IMAGE_URI) $(IMAGE_URI)

docker-push: docker-auth docker-build
	docker push $(IMAGE_URI)

pipeline-compile:
	PIPELINE_IMAGE_URI=$(IMAGE_URI) poetry run python pipelines/pipeline.py

pipeline-deploy: pipeline-compile
	gsutil cp $(PIPELINE_PACKAGE) $(PIPELINE_TEMPLATE_GCS)

pipeline-run:
	poetry run python scripts/submit_vertex_pipeline.py \
		--project-id $(PROJECT_ID) \
		--region $(REGION) \
		--pipeline-root $(PIPELINE_ROOT) \
		--template-path $(PIPELINE_TEMPLATE_GCS) \
		--display-name $(PIPELINE_NAME) \
		--config-path $(CONFIG_PATH) \
		--min-roc-auc $(MIN_ROC_AUC)

gcp-all: docker-push pipeline-deploy pipeline-run
