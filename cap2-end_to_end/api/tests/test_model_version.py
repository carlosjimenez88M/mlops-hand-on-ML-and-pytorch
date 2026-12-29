"""The API reports the version it loaded, not the alias that led to it."""

import mlflow
import pytest
from app.core.model_loader import ModelLoader
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


@pytest.fixture
def registry(tmp_path, monkeypatch):
    previous_uri = mlflow.get_tracking_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("registry", artifact_location=(tmp_path / "artifacts").as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "registry")
    for price in (100.0, 200.0):
        model = Pipeline(
            [
                ("preprocessing", FunctionTransformer()),
                ("model", DummyRegressor(strategy="constant", constant=price)),
            ]
        ).fit([[0.0]], [0.0])
        with mlflow.start_run():
            mlflow.sklearn.log_model(model, name="model", registered_model_name="housing")
    yield uri
    mlflow.set_tracking_uri(previous_uri)


def test_reported_version_does_not_move_with_the_alias(registry):
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("housing", "staging", "2")
    loader = ModelLoader()
    model = loader.load_from_mlflow("housing", stage="Staging", tracking_uri=registry)

    client.set_registered_model_alias("housing", "staging", "1")

    assert loader.model_version == "models:/housing/2"
    assert model.predict([[0.0]])[0] == 200.0
