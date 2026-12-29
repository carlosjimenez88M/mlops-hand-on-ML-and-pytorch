"""
Model Selection Step - Main Entry Point
Author: Carlos Daniel Jiménez
Date: 2026-01-13
"""

import logging
import sys
from argparse import ArgumentParser
from pathlib import Path

import mlflow
import yaml
from model_selector import ModelSelector

from models import (
    BestModelSummary,
    ModelCvMetrics,
    ModelMetrics,
    ModelSelectionArtifact,
    ModelSelectionConfig,
)

try:
    sys.path.insert(0, str(__file__).rsplit("/", 6)[0])
    from src.utils.colored_logger import setup_colored_logger

    logger = setup_colored_logger(__name__)
except (ImportError, Exception):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)


def save_model_selection_summary(result_data: dict) -> Path:
    """Persist best-model summary for downstream sweep step."""
    best_result = result_data["all_results"][result_data["best_model_name"]]
    summary = ModelSelectionArtifact(
        best_model=BestModelSummary(
            best_model_name=result_data["best_model_name"],
            metrics=ModelMetrics(**best_result["metrics"]),
            cv_metrics=ModelCvMetrics(**best_result["cv_metrics"]),
            best_params=best_result["best_params"],
            training_time=best_result["training_time"],
        ),
        all_model_names=sorted(result_data["all_results"].keys()),
    )

    summary_path = Path(__file__).resolve().parent / "best_model_summary.yaml"
    with summary_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(summary.model_dump(mode="json"), file, sort_keys=False)

    return summary_path


def main() -> None:
    """Main entry point for model selection step."""
    parser = ArgumentParser(description="Model Selection for Housing Price Prediction")

    parser.add_argument(
        "--train_artifact_name",
        type=str,
        required=True,
        help="Name of the training data artifact",
    )

    parser.add_argument(
        "--test_artifact_name",
        type=str,
        required=True,
        help="Name of the test data artifact",
    )

    parser.add_argument(
        "--gcs_train_path",
        type=str,
        required=True,
        help="GCS path to training data (without gs://bucket/)",
    )

    parser.add_argument(
        "--gcs_test_path",
        type=str,
        required=True,
        help="GCS path to test data (without gs://bucket/)",
    )

    parser.add_argument("--bucket_name", type=str, required=True, help="GCS bucket name")

    parser.add_argument(
        "--target_column", type=str, default="median_house_value", help="Target column name"
    )

    parser.add_argument(
        "--random_state", type=int, default=42, help="Random state for reproducibility"
    )

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("STEP 5: MODEL SELECTION")
    logger.info("=" * 70)
    logger.info("Configuration validated:")
    logger.info(f"  Train: gs://{args.bucket_name}/{args.gcs_train_path}")
    logger.info(f"  Test: gs://{args.bucket_name}/{args.gcs_test_path}")
    logger.info(f"  Target Column: {args.target_column}")

    config = ModelSelectionConfig(
        train_artifact_name=args.train_artifact_name,
        test_artifact_name=args.test_artifact_name,
        gcs_train_path=args.gcs_train_path,
        gcs_test_path=args.gcs_test_path,
        bucket_name=args.bucket_name,
        target_column=args.target_column,
        random_state=args.random_state,
    )

    # Under `mlflow run` this resumes the run created by the orchestrator.
    with mlflow.start_run(run_name="05_model_selection"):
        result_data = ModelSelector(config).run()
        summary_path = save_model_selection_summary(result_data)
        best_name = result_data["best_model_name"]

        # One child run per algorithm, so the UI can sort and compare them.
        for model_name, res in result_data["all_results"].items():
            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_params({"model_type": model_name, **res["best_params"]})
                mlflow.log_metrics(
                    {
                        **res["metrics"],
                        "cv_mae": res["cv_metrics"]["mean_test_score"],
                        "training_time_s": res["training_time"],
                    }
                )

        mlflow.set_tags({"best_model": best_name, "model_gcs_uri": result_data["model_gcs_uri"]})
        mlflow.log_metrics(
            {
                f"best_{name}": value
                for name, value in result_data["all_results"][best_name]["metrics"].items()
            }
        )
        mlflow.log_artifact(str(summary_path))

        logger.info("Model selection completed successfully!")


if __name__ == "__main__":
    main()
