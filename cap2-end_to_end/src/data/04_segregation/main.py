"""
Data Segregation Step - Main Entry Point
Author: Carlos Daniel Jiménez
Date: 2026-01-13
"""

import argparse
import logging
import sys

import mlflow
from segregator import DataSegregator

from models import SegregationConfig

try:
    sys.path.insert(0, str(__file__).rsplit("/", 5)[0])
    from src.utils.colored_logger import setup_colored_logger

    logger = setup_colored_logger(__name__)
except (ImportError, Exception):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)


def main():
    """Main entry point for data segregation step."""
    parser = argparse.ArgumentParser(description="Data Segregation for Housing Data")

    parser.add_argument(
        "--input_artifact_name", type=str, required=True, help="Name of the input artifact"
    )

    parser.add_argument(
        "--gcs_input_path",
        type=str,
        required=True,
        help="GCS path to input data (without gs://bucket/)",
    )

    parser.add_argument(
        "--gcs_train_output_path",
        type=str,
        required=True,
        help="GCS path for train data (without gs://bucket/)",
    )

    parser.add_argument(
        "--gcs_test_output_path",
        type=str,
        required=True,
        help="GCS path for test data (without gs://bucket/)",
    )

    parser.add_argument(
        "--artifact_root", type=str, required=True, help="Root name for output artifacts"
    )

    parser.add_argument(
        "--artifact_type", type=str, default="segregated_data", help="Type of artifact"
    )

    parser.add_argument("--artifact_description", type=str, default="", help="Artifact description")

    parser.add_argument("--bucket_name", type=str, required=True, help="GCS bucket name")

    parser.add_argument(
        "--test_size", type=float, default=0.2, help="Fraction of data for test set"
    )

    parser.add_argument(
        "--random_state", type=int, default=42, help="Random state for reproducibility"
    )

    parser.add_argument(
        "--target_column", type=str, default="median_house_value", help="Target column name"
    )

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("STEP 4: DATA SEGREGATION")
    logger.info("=" * 70)
    logger.info("Configuration validated:")
    logger.info(f"  Input: gs://{args.bucket_name}/{args.gcs_input_path}")
    logger.info(f"  Train Output: gs://{args.bucket_name}/{args.gcs_train_output_path}")
    logger.info(f"  Test Output: gs://{args.bucket_name}/{args.gcs_test_output_path}")
    logger.info(f"  Test Size: {args.test_size}")
    logger.info(f"  Target Column: {args.target_column}")

    config = SegregationConfig(
        input_artifact_name=args.input_artifact_name,
        gcs_input_path=args.gcs_input_path,
        gcs_train_output_path=args.gcs_train_output_path,
        gcs_test_output_path=args.gcs_test_output_path,
        artifact_root=args.artifact_root,
        artifact_type=args.artifact_type,
        artifact_description=args.artifact_description,
        bucket_name=args.bucket_name,
        test_size=args.test_size,
        random_state=args.random_state,
        target_column=args.target_column,
    )

    # Under `mlflow run` this resumes the run created by the orchestrator.
    with mlflow.start_run(run_name="04_segregation"):
        segregator = DataSegregator(config)
        result_data = segregator.run()
        train_data, test_data = result_data["train_data"], result_data["test_data"]
        result = result_data["result"]

        mlflow.log_metrics(
            {"train_samples": result.train_samples, "test_samples": result.test_samples}
        )

        # MLflow stores a digest and the address of each split; the data stays in GCS.
        for context, frame, uri in (
            ("training", train_data, result.train_gcs_uri),
            ("testing", test_data, result.test_gcs_uri),
        ):
            mlflow.log_input(
                mlflow.data.from_pandas(
                    frame,
                    source=uri,
                    targets=args.target_column,
                    name=f"{args.artifact_root}_{context}",
                ),
                context=context,
            )

        plot_path = segregator.create_distribution_plots(train_data, test_data)
        if plot_path and plot_path.exists():
            mlflow.log_artifact(str(plot_path), artifact_path="plots")

        stats_table = segregator.create_statistics_table(train_data, test_data)
        if stats_table is not None:
            mlflow.log_table(stats_table, "train_test_statistics.json")

        logger.info("Data segregation completed successfully!")


if __name__ == "__main__":
    main()
