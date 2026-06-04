from kfp import dsl


@dsl.container_component
def data_fetch_component(
    config_path: str,
    output_data_path: dsl.OutputPath(str),
):
    return dsl.ContainerSpec(
        image="REGION-docker.pkg.dev/PROJECT_ID/mlops-containers/mlops-poetry-ml:latest",
        command=["python", "-m", "src.data_fetch.fetch_data"],
        args=[
            "--config-path",
            config_path,
            "--output-data-path",
            output_data_path,
        ],
    )