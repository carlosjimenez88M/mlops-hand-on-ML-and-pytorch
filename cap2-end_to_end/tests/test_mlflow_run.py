"""What `mlflow run .` hands to main.py must reach every step of the pipeline."""

import os
import subprocess
import sys
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from test_preprocessing_parity import PROJECT_ROOT, _load_module

CONFIG = {
    "main": {"project_name": "test-project", "experiment_name": "test-experiment"},
    "gcs": {"bucket_name": "test-bucket"},
}


@pytest.fixture
def pipeline(monkeypatch):
    """Load the root main.py without the developer's .env, and undo what it sets."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI", "MLFLOW_RUN_ID"):
        # Set first, so that pytest restores the variable even when it didn't exist.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    previous_uri = mlflow.get_tracking_uri()
    yield _load_module("pipeline_main", PROJECT_ROOT / "main.py")
    mlflow.set_tracking_uri(previous_uri)
    sys.modules.pop("pipeline_main", None)


def test_steps_write_to_the_database_mlflow_run_opened(pipeline, tmp_path: Path, monkeypatch):
    """`mlflow run .` passes a relative address, and each step runs in its own folder."""
    step_dir = tmp_path / "step"
    step_dir.mkdir()
    (step_dir / "MLproject").write_text(
        f"name: step\nentry_points:\n  main:\n    command: '\"{sys.executable}\" step.py'\n",
        encoding="utf-8",
    )
    (step_dir / "step.py").write_text(
        "import mlflow\n\nwith mlflow.start_run():\n    mlflow.log_metric('rows', 1)\n",
        encoding="utf-8",
    )

    # What the MLflow CLI does before it starts main.py.
    monkeypatch.chdir(tmp_path)
    parent = MlflowClient("sqlite:///mlflow.db").create_run("0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    monkeypatch.setenv("MLFLOW_RUN_ID", parent.info.run_id)

    pipeline.setup_environment(CONFIG)
    with mlflow.start_run():
        step = mlflow.run(uri=str(step_dir), env_manager="local")

    assert step.get_status() == "FINISHED"
    data = mlflow.get_run(step.run_id).data
    assert data.metrics == {"rows": 1.0}
    assert data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert not (step_dir / "mlflow.db").exists()


@pytest.mark.parametrize(
    "uri",
    [
        "sqlite:////srv/mlflow/mlflow.db",
        "sqlite:///:memory:",
        "postgresql://user:password@db/mlflow",
        "https://mlflow.example.com",
        "file:///srv/mlruns",
        "databricks",
    ],
)
def test_other_addresses_are_left_alone(pipeline, uri: str):
    assert pipeline.absolute_sqlite_uri(uri) == uri


def test_relative_address_keeps_its_options(pipeline, tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert (
        pipeline.absolute_sqlite_uri("sqlite:///data/mlflow.db?timeout=30")
        == f"sqlite:///{Path.cwd()}/data/mlflow.db?timeout=30"
    )


def test_main_ignores_the_empty_argument_mlflow_run_passes(tmp_path: Path):
    """Without `-P hydra_overrides=...`, the command MLflow runs is `python main.py ''`."""
    result = subprocess.run(
        [sys.executable, "main.py", "", "main.execute_steps=[]", f"hydra.run.dir={tmp_path}"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "GCP_PROJECT_ID": "test-project",
            "GCS_BUCKET_NAME": "test-bucket",
            "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
    )
    assert result.returncode == 0, result.stderr
