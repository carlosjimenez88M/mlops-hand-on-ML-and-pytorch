"""
MLOps Pipeline Orchestrator
Author: Carlos Daniel Jiménez
Date: 2025-01-13

This script orchestrates the complete ML pipeline using MLflow and Hydra.
It executes each step sequentially based on the configuration.
"""

import os
import sys
from pathlib import Path
from typing import List

import hydra
import yaml
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

# Load environment variables from .env file only when running in a real shell
# context (tests may intentionally run with a near-empty environment).
_MINIMAL_ENV_KEYS = {"PATH", "LC_CTYPE"}
if any(key not in _MINIMAL_ENV_KEYS for key in os.environ):
    load_dotenv()

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def validate_environment_variables() -> None:
    """
    Validate that required environment variables are set before pipeline execution.
    Raises SystemExit if critical variables are missing.
    """
    required_vars = {
        "GCP_PROJECT_ID": "Google Cloud Project ID",
        "GCS_BUCKET_NAME": "Google Cloud Storage Bucket Name",
    }

    missing_vars = []
    for var, description in required_vars.items():
        value = os.getenv(var)
        if not value:
            missing_vars.append(f"  - {var}: {description}")

    if missing_vars:
        print("\n" + "=" * 70)
        print("  CONFIGURATION ERROR")
        print("=" * 70)
        print("\nThe following required environment variables are missing or invalid:\n")
        print("\n".join(missing_vars))
        print("\nPlease set these variables in your .env file or environment.")
        print("\nExample .env file:")
        print("-" * 70)
        print("GCP_PROJECT_ID=your-project-id")
        print("GCS_BUCKET_NAME=your-bucket-name")
        print("-" * 70)
        print("=" * 70 + "\n")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  ENVIRONMENT VALIDATION PASSED")
    print("=" * 70)
    print("All required environment variables are set.")
    print("=" * 70 + "\n")


def absolute_sqlite_uri(uri: str) -> str:
    """
    Anchor a relative SQLite address to the current folder. Any other address is left alone.

    `mlflow run .` hands down its default, `sqlite:///mlflow.db`. Every step runs in its own
    folder, so a relative path would open a new, empty database in each one.
    """
    prefix = "sqlite:///"
    path = uri.removeprefix(prefix)
    if not uri.startswith(prefix) or path in {"", ":memory:"} or Path(path).is_absolute():
        return uri
    return f"{prefix}{Path.cwd() / path}"


def setup_environment(config: DictConfig) -> None:
    """
    Setup environment variables for the pipeline execution.

    Args:
        config: Hydra configuration
    """
    # Configure MLflow tracking backend.
    # Use SQLite by default to avoid deprecated filesystem backend warnings.
    default_tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').resolve()}"
    tracking_uri = absolute_sqlite_uri(os.getenv("MLFLOW_TRACKING_URI") or default_tracking_uri)
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ.setdefault("MLFLOW_REGISTRY_URI", tracking_uri)

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    # `mlflow run .` already created a run; keep its experiment instead of switching.
    if not os.getenv("MLFLOW_RUN_ID"):
        mlflow.set_experiment(config["main"]["experiment_name"])

    print("\n" + "=" * 70)
    print("  MLOPS PIPELINE ORCHESTRATOR")
    print("=" * 70)
    print(f"  Project: {config['main']['project_name']}")
    print(f"  Experiment: {config['main']['experiment_name']}")
    print(f"  GCS Bucket: {config['gcs']['bucket_name']}")
    print(f"  MLflow Tracking URI: {tracking_uri}")
    print("=" * 70 + "\n")


def get_steps_to_execute(config: DictConfig) -> List[str]:
    """
    Parse and return the list of steps to execute.

    Args:
        config: Hydra configuration

    Returns:
        List of step names to execute
    """
    execute_steps = config["main"]["execute_steps"]

    if isinstance(execute_steps, str):
        steps = [s.strip() for s in execute_steps.split(",")]
    else:
        steps = list(execute_steps)

    print(f"Steps to execute: {', '.join(steps)}\n")
    return steps


def run_download_data(config: DictConfig, root_path: Path) -> None:
    """
    Execute the data download step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 1: DOWNLOAD DATA")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "data" / "01_download_data"

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "file_url": config["download_data"]["file_url"],
            "artifact_name": config["download_data"]["artifact_name"],
            "artifact_type": config["download_data"]["artifact_type"],
            "artifact_description": config["download_data"]["artifact_description"],
            "gcs_output_path": config["download_data"]["gcs_output_path"],
            "bucket_name": config["gcs"]["bucket_name"],
        },
    )

    print("\nData download completed successfully!\n")


def run_preprocessing_and_imputation(config: DictConfig, root_path: Path) -> None:
    """
    Execute the preprocessing and imputation step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 2: PREPROCESSING AND IMPUTATION")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "data" / "02_preprocessing_and_imputation"

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "input_artifact_name": config["preprocessing"]["input_artifact_name"],
            "gcs_input_path": config["preprocessing"]["gcs_input_path"],
            "gcs_output_path": config["preprocessing"]["gcs_output_path"],
            "artifact_name": config["preprocessing"]["artifact_name"],
            "artifact_type": config["preprocessing"]["artifact_type"],
            "artifact_description": config["preprocessing"]["artifact_description"],
            "bucket_name": config["gcs"]["bucket_name"],
            "imputation_strategy": config["preprocessing"]["imputation_strategy"],
            "create_features": config["preprocessing"]["create_features"],
        },
    )

    print("\nPreprocessing and imputation completed successfully!\n")


def run_feature_engineering(config: DictConfig, root_path: Path) -> None:
    """
    Execute the feature engineering step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 3: FEATURE ENGINEERING")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "data" / "03_feature_engineering"

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "input_artifact_name": config["feature_engineering"]["input_artifact_name"],
            "gcs_input_path": config["feature_engineering"]["gcs_input_path"],
            "gcs_output_path": config["feature_engineering"]["gcs_output_path"],
            "gcs_pipeline_output_path": config["feature_engineering"].get(
                "gcs_pipeline_output_path",
                "data/03-features/preprocessing_pipeline.pkl",
            ),
            "artifact_name": config["feature_engineering"]["artifact_name"],
            "artifact_type": config["feature_engineering"]["artifact_type"],
            "artifact_description": config["feature_engineering"]["artifact_description"],
            "bucket_name": config["gcs"]["bucket_name"],
            "n_clusters": config["feature_engineering"]["n_clusters"],
            "gamma": config["feature_engineering"]["gamma"],
            "random_state": config["feature_engineering"]["random_state"],
            "optimize_hyperparams": config["feature_engineering"]["optimize_hyperparams"],
        },
    )

    print("\nFeature engineering completed successfully!\n")


def run_segregation(config: DictConfig, root_path: Path) -> None:
    """
    Execute the data segregation step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 4: DATA SEGREGATION")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "data" / "04_segregation"

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "input_artifact_name": config["segregation"]["input_artifact_name"],
            "gcs_input_path": config["segregation"]["gcs_input_path"],
            "gcs_train_output_path": config["segregation"]["gcs_train_output_path"],
            "gcs_test_output_path": config["segregation"]["gcs_test_output_path"],
            "artifact_root": config["segregation"]["artifact_root"],
            "artifact_type": config["segregation"]["artifact_type"],
            "artifact_description": config["segregation"]["artifact_description"],
            "bucket_name": config["gcs"]["bucket_name"],
            "test_size": config["segregation"]["test_size"],
            "random_state": config["segregation"]["random_state"],
            "target_column": config["segregation"]["target_column"],
        },
    )

    print("\nData segregation completed successfully!\n")


def run_model_selection(config: DictConfig, root_path: Path) -> None:
    """
    Execute the model selection step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 5: MODEL SELECTION")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "model" / "05_model_selection"

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "train_artifact_name": config["model_selection"]["train_artifact_name"],
            "test_artifact_name": config["model_selection"]["test_artifact_name"],
            "gcs_train_path": config["model_selection"]["gcs_train_path"],
            "gcs_test_path": config["model_selection"]["gcs_test_path"],
            "bucket_name": config["gcs"]["bucket_name"],
            "target_column": config["model_selection"]["target_column"],
            "random_state": config["model_selection"]["random_state"],
        },
    )

    print("\nModel selection completed successfully!\n")


def run_sweep(config: DictConfig, root_path: Path) -> None:
    """
    Execute the hyperparameter sweep step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 6: HYPERPARAMETER SWEEP")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "model" / "06_sweep"

    model_selection_summary_path = (
        root_path / "src" / "model" / "05_model_selection" / "best_model_summary.yaml"
    )
    best_model_type = config["sweep"]["best_model_type"]

    if model_selection_summary_path.exists():
        try:
            with model_selection_summary_path.open("r", encoding="utf-8") as file:
                summary_data = yaml.safe_load(file) or {}

            selected_model = summary_data.get("best_model", {}).get("best_model_name")
        except Exception as parse_error:
            selected_model = None
            print(
                f"  Failed to parse {model_selection_summary_path}: {parse_error}. "
                f"Using fallback: {best_model_type}"
            )

        if isinstance(selected_model, str) and selected_model.strip():
            best_model_type = selected_model
            print(f"  Detected selected model from step 05: {best_model_type}")
        else:
            print(
                f"  Could not parse best model from {model_selection_summary_path}. "
                f"Using fallback: {best_model_type}"
            )
    else:
        print(
            "  best_model_summary.yaml not found. "
            f"Using configured fallback model: {best_model_type}"
        )

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "train_artifact_name": config["sweep"]["train_artifact_name"],
            "test_artifact_name": config["sweep"]["test_artifact_name"],
            "gcs_train_path": config["sweep"]["gcs_train_path"],
            "gcs_test_path": config["sweep"]["gcs_test_path"],
            "bucket_name": config["gcs"]["bucket_name"],
            "best_model_type": best_model_type,
            "target_column": config["sweep"]["target_column"],
            "sweep_count": config["sweep"]["sweep_count"],
            "random_state": config["sweep"]["random_state"],
        },
    )

    print("\nHyperparameter sweep completed successfully!\n")


def run_registration(config: DictConfig, root_path: Path) -> None:
    """
    Execute the model registration step.

    Args:
        config: Hydra configuration
        root_path: Project root path
    """
    print("\n" + "=" * 70)
    print("  STEP 7: MODEL REGISTRATION")
    print("=" * 70)

    import mlflow

    step_path = root_path / "src" / "model" / "07_registration"

    # Convert best_params_path to absolute path
    best_params_path = config["registration"]["best_params_path"]
    if not Path(best_params_path).is_absolute():
        best_params_path = str(root_path / best_params_path)

    mlflow.run(
        uri=str(step_path),
        entry_point="main",
        run_name=step_path.name,
        env_manager="local",
        parameters={
            "bucket_name": config["gcs"]["bucket_name"],
            "gcs_train_path": config["registration"]["gcs_train_path"],
            "gcs_test_path": config["registration"]["gcs_test_path"],
            "gcs_preprocessing_pipeline_path": config["registration"].get(
                "gcs_preprocessing_pipeline_path",
                "data/03-features/preprocessing_pipeline.pkl",
            ),
            "best_params_path": best_params_path,
            "registered_model_name": config["registration"]["registered_model_name"],
            "model_stage": config["registration"]["model_stage"],
            "target_column": config["registration"]["target_column"],
        },
    )

    print("\nModel registration completed successfully!\n")


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def go(config: DictConfig) -> None:
    """
    Main orchestrator function that executes the ML pipeline.

    Args:
        config: Hydra configuration loaded from config.yaml
    """
    # Validate required environment variables before starting
    validate_environment_variables()

    # Setup environment
    setup_environment(config)

    # Get project root path
    root_path = Path(hydra.utils.get_original_cwd())

    # Get steps to execute
    steps_to_execute = get_steps_to_execute(config)

    # Track start time
    import time

    import mlflow

    start_time = time.time()

    # Every step launched below becomes a child of this run.
    pipeline_run = mlflow.start_run(run_name=config["main"]["experiment_name"])
    mlflow.log_dict(OmegaConf.to_container(config, resolve=True), "config/pipeline_config.yaml")

    try:
        # Execute each step based on configuration
        if "01_download_data" in steps_to_execute:
            run_download_data(config, root_path)

        if "02_preprocessing_and_imputation" in steps_to_execute:
            run_preprocessing_and_imputation(config, root_path)

        if "03_feature_engineering" in steps_to_execute:
            run_feature_engineering(config, root_path)

        if "04_segregation" in steps_to_execute:
            run_segregation(config, root_path)

        if "05_model_selection" in steps_to_execute:
            run_model_selection(config, root_path)

        if "06_sweep" in steps_to_execute:
            run_sweep(config, root_path)

        if "07_registration" in steps_to_execute:
            run_registration(config, root_path)

        # Print summary
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 70)
        print("  PIPELINE EXECUTION SUMMARY")
        print("=" * 70)
        print("  All steps completed successfully!")
        print(f"  Total execution time: {elapsed_time:.2f} seconds")
        print(f"  GCS Bucket: gs://{config['gcs']['bucket_name']}")
        print(f"  MLflow Tracking URI: {os.environ['MLFLOW_TRACKING_URI']}")
        print(f"  MLflow Run: {pipeline_run.info.run_id}")
        print("=" * 70 + "\n")
        mlflow.end_run()

    except Exception as e:
        mlflow.end_run(status="FAILED")
        print("\n" + "=" * 70)
        print("  PIPELINE EXECUTION FAILED")
        print("=" * 70)
        print(f"  Error: {str(e)}")
        print("=" * 70 + "\n")
        raise


if __name__ == "__main__":
    # With no overrides, `mlflow run .` still passes an empty argument, and Hydra rejects it.
    sys.argv = [argument for argument in sys.argv if argument]
    go()
