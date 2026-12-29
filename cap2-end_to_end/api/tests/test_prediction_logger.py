"""Prediction logs reach MLflow, and their absence never breaks the API."""

import mlflow
from app.core.prediction_logger import PredictionLogger


def test_disabled_without_tracking_uri():
    prediction_logger = PredictionLogger(tracking_uri="")
    prediction_logger.log_prediction([{"median_income": 1.0}], [100.0], 1.0)
    prediction_logger.log_error("validation")
    prediction_logger.close()
    assert not prediction_logger.enabled


def test_metrics_arrive_after_close(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    prediction_logger = PredictionLogger(tracking_uri=uri, experiment="serving")
    prediction_logger.set_model_version("models:/housing_price_model/1")
    prediction_logger.log_prediction(
        [{"median_income": 2.0}, {"median_income": 4.0}], [100.0, 300.0], 5.0
    )
    prediction_logger.log_prediction([{"median_income": 8.0}], [500.0], 6.0)
    prediction_logger.log_error("prediction")
    prediction_logger.close()

    run = mlflow.MlflowClient(tracking_uri=uri).get_run(prediction_logger._run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["model_version"] == "models:/housing_price_model/1"
    assert run.data.metrics["prediction_mean"] == 500.0
    assert run.data.metrics["errors_prediction"] == 1.0
    history = mlflow.MlflowClient(tracking_uri=uri).get_metric_history(
        prediction_logger._run_id, "input_median_income_mean"
    )
    assert [(point.step, point.value) for point in history] == [(1, 3.0), (2, 8.0)]
