from kfp import dsl
from kfp import compiler


IMAGE_URI = "REGION-docker.pkg.dev/PROJECT_ID/mlops-containers/mlops-poetry-ml:latest"


@dsl.container_component
def fetch_data_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.data_fetch.fetch_data"],
        args=["--config-path", config_path],
    )


@dsl.container_component
def process_data_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.data_process.process_data"],
        args=["--config-path", config_path],
    )


@dsl.container_component
def feature_engineering_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.feature_engineering.build_features"],
        args=["--config-path", config_path],
    )


@dsl.container_component
def train_model_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.model_train.train"],
        args=["--config-path", config_path],
    )


@dsl.container_component
def evaluate_model_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.model_eval.evaluate"],
        args=["--config-path", config_path],
    )


@dsl.container_component
def inference_op(config_path: str):
    return dsl.ContainerSpec(
        image=IMAGE_URI,
        command=["python", "-m", "src.inference.predict"],
        args=["--config-path", config_path],
    )


@dsl.pipeline(
    name="production-mlops-pipeline",
    description="Model-agnostic end-to-end MLOps pipeline using Kubeflow and GCP",
)
def mlops_pipeline(
    config_path: str = "config/config.yaml",
):
    fetch_task = fetch_data_op(config_path=config_path)

    process_task = process_data_op(config_path=config_path)
    process_task.after(fetch_task)

    feature_task = feature_engineering_op(config_path=config_path)
    feature_task.after(process_task)

    train_task = train_model_op(config_path=config_path)
    train_task.after(feature_task)

    eval_task = evaluate_model_op(config_path=config_path)
    eval_task.after(train_task)

    inference_task = inference_op(config_path=config_path)
    inference_task.after(eval_task)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mlops_pipeline,
        package_path="mlops_pipeline.yaml",
    )