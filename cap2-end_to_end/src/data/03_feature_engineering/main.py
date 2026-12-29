"""
Feature Engineering Step - Main Entry Point
Author: Carlos Daniel Jiménez
Date: 2026-01-13
"""

import argparse
import logging
import sys

import mlflow
from feature_engineer import FeatureEngineer

from models import FeatureEngineeringConfig

try:
    sys.path.insert(0, str(__file__).rsplit("/", 5)[0])
    from src.utils.colored_logger import setup_colored_logger

    logger = setup_colored_logger(__name__)
except (ImportError, Exception):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)


def main():
    """Main entry point for feature engineering step."""
    parser = argparse.ArgumentParser(description="Feature Engineering for Housing Data")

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
        "--gcs_output_path",
        type=str,
        required=True,
        help="GCS path for processed data (without gs://bucket/)",
    )

    parser.add_argument(
        "--gcs_pipeline_output_path",
        type=str,
        default="data/03-features/preprocessing_pipeline.pkl",
        help="GCS path for fitted preprocessing pipeline (without gs://bucket/)",
    )

    parser.add_argument(
        "--artifact_name", type=str, required=True, help="Name of the output artifact"
    )

    parser.add_argument(
        "--artifact_type", type=str, default="engineered_features", help="Type of artifact"
    )

    parser.add_argument("--artifact_description", type=str, default="", help="Artifact description")

    parser.add_argument("--bucket_name", type=str, required=True, help="GCS bucket name")

    parser.add_argument(
        "--n_clusters", type=int, default=10, help="Number of clusters for geo features"
    )

    parser.add_argument("--gamma", type=float, default=0.1, help="Gamma parameter for clustering")

    parser.add_argument(
        "--random_state", type=int, default=42, help="Random state for reproducibility"
    )

    parser.add_argument(
        "--optimize_hyperparams",
        type=str,
        default="True",
        help="Whether to optimize n_clusters and gamma (True/False)",
    )

    args = parser.parse_args()

    # Convert string to boolean
    optimize_hyperparams = args.optimize_hyperparams.lower() in ["true", "1", "yes"]

    logger.info("=" * 70)
    logger.info("STEP 3: FEATURE ENGINEERING")
    logger.info("=" * 70)
    logger.info("Configuration validated:")
    logger.info(f"  Input: gs://{args.bucket_name}/{args.gcs_input_path}")
    logger.info(f"  Output: gs://{args.bucket_name}/{args.gcs_output_path}")
    logger.info(f"  N Clusters: {args.n_clusters}")
    logger.info(f"  Gamma: {args.gamma}")
    logger.info(f"  Optimize Hyperparams: {optimize_hyperparams}")

    config = FeatureEngineeringConfig(
        input_artifact_name=args.input_artifact_name,
        gcs_input_path=args.gcs_input_path,
        gcs_output_path=args.gcs_output_path,
        gcs_pipeline_output_path=args.gcs_pipeline_output_path,
        artifact_name=args.artifact_name,
        artifact_type=args.artifact_type,
        artifact_description=args.artifact_description,
        bucket_name=args.bucket_name,
        n_clusters=args.n_clusters,
        gamma=args.gamma,
        random_state=args.random_state,
    )

    # Under `mlflow run` this resumes the run created by the orchestrator.
    with mlflow.start_run(run_name="03_feature_engineering"):
        result_data = FeatureEngineer(config).run(optimize_hyperparams=optimize_hyperparams)

        mlflow.set_tags(
            {
                "dataset_name": args.artifact_name,
                "gcs_uri": result_data["gcs_uri"],
                "preprocessing_pipeline_gcs_uri": result_data["pipeline_gcs_uri"],
            }
        )
        if not result_data["optimization_enabled"]:
            if result_data["cluster_quality_score"] is not None:
                mlflow.log_metric(
                    "best_cluster_quality_score", result_data["cluster_quality_score"]
                )

        logger.info("Feature engineering completed successfully!")


if __name__ == "__main__":
    main()
