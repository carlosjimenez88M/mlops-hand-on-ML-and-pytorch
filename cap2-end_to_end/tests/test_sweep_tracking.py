"""The sweep selects on the training split only and leaves one MLflow run per trial."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from test_preprocessing_parity import PROJECT_ROOT, _isolated_step_imports, _load_module


def _frame(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, 3))
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["median_house_value"] = 200_000 + 30_000 * x[:, 0] + rng.normal(0, 5_000, n_rows)
    return frame


def test_sweep_tracks_trials_and_scores_test_once(tmp_path: Path, monkeypatch):
    step_dir = PROJECT_ROOT / "src" / "model" / "06_sweep"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    previous_uri = mlflow.get_tracking_uri()
    frames = {"train": _frame(240, 0), "test": _frame(60, 1)}

    with _isolated_step_imports(step_dir):
        models = _load_module("models", step_dir / "models.py")
        utils = _load_module("utils", step_dir / "utils.py")
        monkeypatch.setattr(utils.storage, "Client", lambda: _NullClient())
        main = _load_module("main", step_dir / "main.py")
        # best_params.yaml is written next to the module: point it at tmp_path.
        monkeypatch.setattr(main, "__file__", str(tmp_path / "main.py"))

        evaluated_sizes: list[int] = []
        real_evaluate = main.evaluate_model

        def _spy(model, x_test, y_test):
            evaluated_sizes.append(len(x_test))
            return real_evaluate(model=model, x_test=x_test, y_test=y_test)

        monkeypatch.setattr(main, "evaluate_model", _spy)

        config = models.SweepExecutionConfig(
            train_artifact_name="train",
            test_artifact_name="test",
            gcs_train_path="train",
            gcs_test_path="test",
            bucket_name="bucket",
            best_model_type="DecisionTree",
            sweep_count=12,
        )
        workflow = main.BayesianSweepWorkflow(config)
        workflow.repository.download_dataframe = lambda path: frames[path]

        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.create_experiment("sweep-test", artifact_location=(tmp_path / "art").as_uri())
            # Not set_experiment(): its choice would outlive this test.
            monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "sweep-test")
            sweep_id, output_path = workflow.run()
            client = mlflow.MlflowClient()
            sweep_run = client.get_run(sweep_id)
            trials = client.search_runs(
                [sweep_run.info.experiment_id],
                filter_string=f"tags.mlflow.parentRunId = '{sweep_id}'",
            )
        finally:
            mlflow.set_tracking_uri(previous_uri)

    # 60 test rows are scored exactly once; every other evaluation is an 80-row training fold.
    assert evaluated_sizes.count(60) == 1
    assert set(evaluated_sizes) == {60, 80}

    assert {item.dataset.name for item in sweep_run.inputs.dataset_inputs} == {
        "housing_data_training",
        "housing_data_testing",
    }
    assert len(trials) == 12
    complete = [run for run in trials if run.data.tags["trial_state"] == "complete"]
    best = min(complete, key=lambda run: run.data.metrics["cv_wmape"])
    params = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    assert params["sweep_id"] == sweep_id
    assert params["best_run_id"] == best.info.run_id
    assert params["metrics"]["wmape"] == sweep_run.data.metrics["test_wmape"]


class _NullClient:
    def bucket(self, _name: str) -> None:
        return None
