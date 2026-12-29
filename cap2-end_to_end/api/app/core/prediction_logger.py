"""MLflow logger for API predictions monitoring."""

import logging
import threading
import time
from typing import Dict, List, Optional

from mlflow.entities import Metric
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


class PredictionLogger:
    """Log one point per request to a single MLflow run, without blocking the response."""

    def __init__(self, tracking_uri: str = "", experiment: str = "housing-api-predictions"):
        """
        Open the run that collects this process's predictions.

        Args:
            tracking_uri: MLflow tracking server. Logging is disabled when empty.
            experiment: Experiment that groups serving runs, apart from training
        """
        self.enabled = bool(tracking_uri and experiment)
        self._client: Optional[MlflowClient] = None
        self._run_id: Optional[str] = None
        self._step = 0
        self._errors = 0
        self._lock = threading.Lock()

        if not self.enabled:
            logger.info("Prediction logging disabled")
            return

        try:
            self._client = MlflowClient(tracking_uri=tracking_uri)
            found = self._client.get_experiment_by_name(experiment)
            experiment_id = (
                found.experiment_id if found else self._client.create_experiment(experiment)
            )
            run = self._client.create_run(experiment_id, run_name="api-inference")
            self._run_id = run.info.run_id
            logger.info(f"Logging predictions to MLflow run {self._run_id}")
        except Exception as e:
            logger.warning(f"Failed to initialize prediction logging: {str(e)}")
            self.enabled = False

    def _log(self, values: Dict[str, float], step: int) -> None:
        """Queue metrics; MLflow sends them from a background thread."""
        timestamp = int(time.time() * 1000)
        metrics = [Metric(key, float(value), timestamp, step) for key, value in values.items()]
        self._client.log_batch(self._run_id, metrics=metrics, synchronous=False)

    def set_model_version(self, model_version: str) -> None:
        """Record which model answers in this run."""
        if not self.enabled:
            return
        try:
            self._client.set_tag(self._run_id, "model_version", model_version)
        except Exception as e:
            logger.error(f"Failed to tag model version: {str(e)}")

    def log_prediction(
        self, features: List[Dict], predictions: List[float], response_time_ms: float
    ) -> None:
        """Log aggregates of one request. Raw features are not stored."""
        if not self.enabled:
            return

        try:
            with self._lock:
                self._step += 1
                step = self._step
            incomes = [feature["median_income"] for feature in features]
            self._log(
                {
                    "prediction_count": len(predictions),
                    "prediction_mean": sum(predictions) / len(predictions),
                    "prediction_min": min(predictions),
                    "prediction_max": max(predictions),
                    "input_median_income_mean": sum(incomes) / len(incomes),
                    "response_time_ms": response_time_ms,
                },
                step,
            )
        except Exception as e:
            logger.error(f"Failed to log prediction: {str(e)}")

    def log_error(self, error_type: str) -> None:
        """Count a failed prediction by type."""
        if not self.enabled:
            return

        try:
            with self._lock:
                self._errors += 1
                errors = self._errors
            self._log({f"errors_{error_type}": 1}, errors)
        except Exception as e:
            logger.error(f"Failed to log error: {str(e)}")

    def close(self) -> None:
        """Send what is queued and finish the run."""
        if not self.enabled:
            return
        try:
            import mlflow

            mlflow.flush_async_logging()
            self._client.set_terminated(self._run_id)
        except Exception as e:
            logger.error(f"Failed to close prediction logging: {str(e)}")
