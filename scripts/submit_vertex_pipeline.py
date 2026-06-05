import argparse
from datetime import datetime, timezone

from google.cloud import aiplatform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit a Vertex AI pipeline job.")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--pipeline-root", required=True)
    parser.add_argument("--template-path", required=True)
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--config-path", default="config/config.yaml")
    parser.add_argument("--min-roc-auc", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    aiplatform.init(
        project=args.project_id,
        location=args.region,
        staging_bucket=args.pipeline_root,
    )

    job = aiplatform.PipelineJob(
        display_name=f"{args.display_name}-{timestamp}",
        template_path=args.template_path,
        pipeline_root=args.pipeline_root,
        parameter_values={
            "config_path": args.config_path,
            "min_roc_auc": args.min_roc_auc,
        },
        enable_caching=True,
    )
    job.run(sync=False)

    print(f"Submitted Vertex AI pipeline job: {job.resource_name}")


if __name__ == "__main__":
    main()
