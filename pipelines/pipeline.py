import os

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output, OutputPath


IMAGE_URI = os.getenv(
    "PIPELINE_IMAGE_URI",
    "REGION-docker.pkg.dev/PROJECT_ID/mlops-containers/mlops-poetry-ml:latest",
)


@dsl.container_component
def fetch_data_op(config_path: str, raw_data: Output[Dataset]):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.data_fetch.fetch_data"],
        args=[
            "--config-path",
            config_path,
            "--output-path",
            raw_data.path,
        ],
    )


@dsl.container_component
def process_data_op(
    config_path: str,
    raw_data: Input[Dataset],
    train_data: Output[Dataset],
    test_data: Output[Dataset],
):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.data_process.process_data"],
        args=[
            "--config-path",
            config_path,
            "--raw-path",
            raw_data.path,
            "--train-path",
            train_data.path,
            "--test-path",
            test_data.path,
        ],
    )


@dsl.container_component
def feature_engineering_op(
    config_path: str,
    train_data: Input[Dataset],
    test_data: Input[Dataset],
    x_train: Output[Dataset],
    x_test: Output[Dataset],
    y_train: Output[Dataset],
    y_test: Output[Dataset],
    preprocessor: Output[Model],
):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.feature_engineering.build_features"],
        args=[
            "--config-path",
            config_path,
            "--train-path",
            train_data.path,
            "--test-path",
            test_data.path,
            "--x-train-path",
            x_train.path,
            "--x-test-path",
            x_test.path,
            "--y-train-path",
            y_train.path,
            "--y-test-path",
            y_test.path,
            "--preprocessor-path",
            preprocessor.path,
        ],
    )


@dsl.container_component
def train_model_op(
    config_path: str,
    x_train: Input[Dataset],
    y_train: Input[Dataset],
    model: Output[Model],
):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.model_train.train"],
        args=[
            "--config-path",
            config_path,
            "--x-train-path",
            x_train.path,
            "--y-train-path",
            y_train.path,
            "--model-path",
            model.path,
        ],
    )


@dsl.container_component
def evaluate_model_op(
    config_path: str,
    model: Input[Model],
    x_test: Input[Dataset],
    y_test: Input[Dataset],
    metrics: Output[Metrics],
    confusion_matrix: Output[Dataset],
    roc_auc: OutputPath(float),
):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.model_eval.evaluate"],
        args=[
            "--config-path",
            config_path,
            "--model-path",
            model.path,
            "--x-test-path",
            x_test.path,
            "--y-test-path",
            y_test.path,
            "--metrics-path",
            metrics.path,
            "--confusion-matrix-path",
            confusion_matrix.path,
            "--roc-auc-output-path",
            roc_auc,
        ],
    )


@dsl.container_component
def inference_op(
    config_path: str,
    model: Input[Model],
    preprocessor: Input[Model],
    input_data: Input[Dataset],
    predictions: Output[Dataset],
):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.inference.predict"],
        args=[
            "--config-path",
            config_path,
            "--model-path",
            model.path,
            "--preprocessor-path",
            preprocessor.path,
            "--input-path",
            input_data.path,
            "--predictions-path",
            predictions.path,
        ],
    )


@dsl.pipeline(
    name="mlops-pipeline",
    description="Model-agnostic end-to-end MLOps pipeline using Kubeflow and GCP",
)
def mlops_pipeline(
    config_path: str = "config/config.yaml",
    min_roc_auc: float = 0.9,
):
    fetch_task = fetch_data_op(config_path=config_path)

    process_task = process_data_op(
        config_path=config_path,
        raw_data=fetch_task.outputs["raw_data"],
    )

    feature_task = feature_engineering_op(
        config_path=config_path,
        train_data=process_task.outputs["train_data"],
        test_data=process_task.outputs["test_data"],
    )

    train_task = train_model_op(
        config_path=config_path,
        x_train=feature_task.outputs["x_train"],
        y_train=feature_task.outputs["y_train"],
    )

    eval_task = evaluate_model_op(
        config_path=config_path,
        model=train_task.outputs["model"],
        x_test=feature_task.outputs["x_test"],
        y_test=feature_task.outputs["y_test"],
    )

    with dsl.If(eval_task.outputs["roc_auc"] >= min_roc_auc, name="model-quality-gate"):
        inference_op(
            config_path=config_path,
            model=train_task.outputs["model"],
            preprocessor=feature_task.outputs["preprocessor"],
            input_data=process_task.outputs["test_data"],
        )


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mlops_pipeline,
        package_path="mlops_pipeline.yaml",
    )
