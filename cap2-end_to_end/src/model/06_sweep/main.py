"""Bayesian hyperparameter search with Optuna, tracked as nested MLflow runs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import KFold

from models import SupportedModelType, SweepBestParams, SweepExecutionConfig
from utils import (
    GCSDataRepository,
    ModelFactory,
    evaluate_model,
    extract_feature_importances,
    prepare_data,
    suggest_params,
    train_model,
)

try:
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.utils.colored_logger import setup_colored_logger

    setup_colored_logger()
    logger = logging.getLogger(__name__)
except (ImportError, Exception):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)


class BayesianSweepWorkflow:
    """Orchestrates model-specific Bayesian sweep execution."""

    def __init__(self, config: SweepExecutionConfig):
        self.config = config
        self.repository = GCSDataRepository(bucket_name=config.bucket_name)

        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None
        self.feature_names: list[str] = []

    def _load_data_once(self) -> None:
        """Load and prepare train/test data a single time for all sweep runs."""
        logger.info("Loading training data from GCS...")
        train_df = self.repository.download_dataframe(self.config.gcs_train_path)
        self._log_split(train_df, self.config.gcs_train_path, "training")
        self.x_train, self.y_train = prepare_data(train_df, self.config.target_column)

        logger.info("Loading test data from GCS...")
        test_df = self.repository.download_dataframe(self.config.gcs_test_path)
        self._log_split(test_df, self.config.gcs_test_path, "testing")
        self.x_test, self.y_test = prepare_data(test_df, self.config.target_column)

        self.feature_names = self.x_train.columns.tolist()

        logger.info("Data cache ready")
        logger.info("  Train: %s", self.x_train.shape)
        logger.info("  Test: %s", self.x_test.shape)
        logger.info("  Features: %s", len(self.feature_names))

    def _log_split(self, frame: pd.DataFrame, gcs_path: str, context: str) -> None:
        """Record the digest and address of a split, to match it with step 04's record."""
        mlflow.log_input(
            mlflow.data.from_pandas(
                frame,
                source=f"gs://{self.config.bucket_name}/{gcs_path}",
                targets=self.config.target_column,
                name=f"housing_data_{context}",
            ),
            context=context,
        )

    def _load_custom_random_forest_config(self) -> dict[str, Any] | None:
        """Load custom RF sweep config when available."""
        if self.config.best_model_type != SupportedModelType.RANDOM_FOREST:
            return None

        config_path = Path(__file__).resolve().parent / self.config.sweep_config
        if not config_path.exists():
            return None

        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        logger.info("Loaded custom sweep config from %s", config_path)
        return config

    def _build_sweep_config(self) -> dict[str, Any]:
        """Build sweep configuration for selected model type."""
        custom = self._load_custom_random_forest_config()
        if custom is not None:
            return custom
        return ModelFactory.build_default_sweep_config(self.config.best_model_type)

    def _objective(self, trial: optuna.Trial, sweep_config: dict[str, Any]) -> float:
        """Score one candidate with cross-validation on the training split only."""
        metric_name = sweep_config["metric"]["name"]
        hyperparameters = ModelFactory.sanitize_params(
            model_type=self.config.best_model_type,
            raw_params=suggest_params(trial, sweep_config["parameters"]),
            random_state=self.config.random_state,
        )
        trial.set_user_attr("hyperparameters", hyperparameters)

        with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True) as run:
            trial.set_user_attr("run_id", run.info.run_id)
            trial.set_user_attr("run_name", run.info.run_name)
            mlflow.log_params(hyperparameters)

            folds = KFold(
                n_splits=self.config.cv_folds, shuffle=True, random_state=self.config.random_state
            )
            scores: list[float] = []
            for fold, (fit_index, validation_index) in enumerate(folds.split(self.x_train)):
                model = train_model(
                    x_train=self.x_train.iloc[fit_index],
                    y_train=self.y_train.iloc[fit_index],
                    model_type=self.config.best_model_type,
                    params=hyperparameters,
                )
                fold_metrics = evaluate_model(
                    model=model,
                    x_test=self.x_train.iloc[validation_index],
                    y_test=self.y_train.iloc[validation_index],
                )
                scores.append(fold_metrics[metric_name])
                mlflow.log_metric(f"fold_{metric_name}", scores[-1], step=fold)

                # One report per fold: this is what lets the pruner stop a bad candidate early.
                trial.report(float(np.mean(scores)), step=fold)
                if fold + 1 < self.config.cv_folds and trial.should_prune():
                    mlflow.set_tag("trial_state", "pruned")
                    raise optuna.TrialPruned()

            mlflow.log_metric(f"cv_{metric_name}", float(np.mean(scores)))
            mlflow.log_metric(f"cv_{metric_name}_std", float(np.std(scores)))
            mlflow.set_tag("trial_state", "complete")
            return float(np.mean(scores))

    def _evaluate_on_test(self, hyperparameters: dict[str, Any]) -> dict[str, float]:
        """Refit the winner on the full training split and touch the test split once."""
        model = train_model(
            x_train=self.x_train,
            y_train=self.y_train,
            model_type=self.config.best_model_type,
            params=hyperparameters,
        )
        importances = extract_feature_importances(model, self.feature_names)
        mlflow.log_dict(importances, "feature_importances.json")
        return evaluate_model(model=model, x_test=self.x_test, y_test=self.y_test)

    def _persist_best_params(
        self, sweep_id: str, best_trial: optuna.trial.FrozenTrial, metrics: dict[str, float]
    ) -> Path:
        """Validate and persist best sweep parameters to YAML output."""
        hyperparameters = best_trial.user_attrs["hyperparameters"]
        required_keys = ModelFactory.required_param_keys(self.config.best_model_type)
        missing = sorted(required_keys - set(hyperparameters.keys()))
        if missing:
            raise ValueError(
                "Missing required hyperparameters in best run: "
                f"{missing} for model {self.config.best_model_type.value}"
            )

        result = SweepBestParams(
            sweep_id=sweep_id,
            best_run_id=best_trial.user_attrs["run_id"],
            best_run_name=best_trial.user_attrs["run_name"],
            model_type=self.config.best_model_type,
            hyperparameters=hyperparameters,
            metrics=metrics,
        )

        output_path = Path(__file__).resolve().parent / "best_params.yaml"
        with output_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(result.model_dump(mode="json"), file, sort_keys=False)

        logger.info("Best sweep parameters saved to %s", output_path)
        return output_path

    def run(self) -> tuple[str, Path]:
        """Execute the complete Bayesian sweep workflow."""
        logger.info("=" * 70)
        logger.info("STEP 6: HYPERPARAMETER SWEEP")
        logger.info("=" * 70)
        logger.info("Model selected for tuning: %s", self.config.best_model_type.value)
        logger.info("Sweep trials: %s", self.config.sweep_count)

        sweep_config = self._build_sweep_config()
        metric_name = sweep_config["metric"]["name"]
        goal = sweep_config["metric"]["goal"]

        # Under `mlflow run` this resumes the run created by the orchestrator.
        with mlflow.start_run(run_name="06_sweep") as sweep_run:
            sweep_id = sweep_run.info.run_id
            self._load_data_once()
            mlflow.log_dict(sweep_config, "sweep_config.yaml")

            study = optuna.create_study(
                direction=goal,
                sampler=optuna.samplers.TPESampler(seed=self.config.random_state),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
            )
            study.optimize(
                lambda trial: self._objective(trial, sweep_config),
                n_trials=self.config.sweep_count,
            )

            best_trial = study.best_trial
            test_metrics = self._evaluate_on_test(best_trial.user_attrs["hyperparameters"])
            pruned = study.get_trials(states=(optuna.trial.TrialState.PRUNED,))

            mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
            mlflow.log_metric(f"best_cv_{metric_name}", best_trial.value)
            mlflow.log_metrics({"trials": len(study.trials), "trials_pruned": len(pruned)})
            mlflow.set_tags(
                {
                    "best_run_id": best_trial.user_attrs["run_id"],
                    "best_run_name": best_trial.user_attrs["run_name"],
                }
            )

            output_path = self._persist_best_params(sweep_id, best_trial, test_metrics)
            mlflow.log_artifact(str(output_path))

        logger.info("Best trial: %s", best_trial.user_attrs["run_name"])
        logger.info("Cross-validated %s: %.4f", metric_name, best_trial.value)
        logger.info("Test %s: %.4f", metric_name, test_metrics[metric_name])

        return sweep_id, output_path


def parse_args() -> SweepExecutionConfig:
    """Parse and validate CLI inputs."""
    parser = argparse.ArgumentParser(description="Bayesian search for model fine-tuning")

    parser.add_argument("--train_artifact_name", type=str, required=True)
    parser.add_argument("--test_artifact_name", type=str, required=True)
    parser.add_argument("--gcs_train_path", type=str, required=True)
    parser.add_argument("--gcs_test_path", type=str, required=True)
    parser.add_argument("--bucket_name", type=str, required=True)
    parser.add_argument("--best_model_type", type=str, default="RandomForest")
    parser.add_argument("--target_column", type=str, default="median_house_value")
    parser.add_argument("--sweep_count", type=int, default=5)
    parser.add_argument("--sweep_config", type=str, default="sweep_config.yaml")
    parser.add_argument("--cv_folds", type=int, default=3)
    parser.add_argument("--random_state", type=int, default=42)

    arguments = parser.parse_args()
    return SweepExecutionConfig(**vars(arguments))


def main() -> None:
    """CLI entry point for sweep step."""
    config = parse_args()
    workflow = BayesianSweepWorkflow(config=config)
    workflow.run()


if __name__ == "__main__":
    main()
