"""End-to-end training-to-serving preprocessing parity tests (Step 03 -> Step 07 -> API)."""

from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_DIR = PROJECT_ROOT / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.core.model_loader import ModelLoader  # noqa: E402


class InMemoryGCSBucket:
    """Minimal in-memory GCS bucket double so tests never touch Google Cloud."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def exists(self) -> bool:
        return True

    def blob(self, path: str) -> InMemoryGCSBlob:
        return InMemoryGCSBlob(self.blobs, path)


class InMemoryGCSBlob:
    """Minimal in-memory GCS blob double."""

    def __init__(self, store: dict[str, bytes], path: str) -> None:
        self._store = store
        self._path = path

    def exists(self) -> bool:
        return self._path in self._store

    def download_as_bytes(self) -> bytes:
        if self._path not in self._store:
            raise FileNotFoundError(f"Blob not found in memory store: {self._path}")
        return self._store[self._path]

    def upload_from_file(self, file_obj: io.BytesIO, content_type: str | None = None) -> None:
        self._store[self._path] = file_obj.read()


@contextmanager
def _isolated_step_imports(step_dir: Path):
    """Temporarily prioritize a pipeline step directory and isolate local module names."""
    isolated_names = ("models", "utils", "config", "feature_engineer", "main")
    saved_modules = {name: sys.modules.pop(name, None) for name in isolated_names}
    saved_path = list(sys.path)
    sys.path.insert(0, str(step_dir))
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_raw_housing_df(n_rows: int = 250, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    categories = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
    ocean_proximity = rng.choice(categories, size=n_rows)
    for idx, cat in enumerate(categories):
        ocean_proximity[idx] = cat

    total_rooms = rng.uniform(50.0, 5000.0, n_rows)
    median_income = rng.uniform(1.0, 12.0, n_rows)
    target = (
        50_000.0
        + 30_000.0 * median_income
        + 40.0 * total_rooms
        - 15_000.0 * (ocean_proximity == "INLAND").astype(float)
        + rng.normal(0.0, 5_000.0, n_rows)
    )

    return pd.DataFrame(
        {
            "longitude": rng.uniform(-124.0, -114.5, n_rows),
            "latitude": rng.uniform(32.5, 41.5, n_rows),
            "housing_median_age": rng.integers(1, 52, n_rows).astype(float),
            "total_rooms": total_rooms,
            "total_bedrooms": np.maximum(10.0, total_rooms * 0.2),
            "population": rng.uniform(100.0, 3500.0, n_rows),
            "households": rng.uniform(50.0, 1200.0, n_rows),
            "median_income": median_income,
            "ocean_proximity": ocean_proximity,
            "median_house_value": np.maximum(20_000.0, target),
        }
    )


def test_step03_step07_and_api_share_fitted_preprocessing(tmp_path: Path, monkeypatch):
    """Step 03 persists fitted preprocessing, Step 07 bundles it, and API reproduces training."""
    fake_bucket = InMemoryGCSBucket()
    raw_df = _make_raw_housing_df()

    raw_buf = io.BytesIO()
    raw_df.to_parquet(raw_buf, index=False)
    fake_bucket.blobs["data/02-processed/housing_processed.parquet"] = raw_buf.getvalue()

    fake_storage_client = MagicMock()
    fake_storage_client.bucket.return_value = fake_bucket

    # 1. Run Step 03 (FeatureEngineer) against in-memory GCS.
    step03_dir = PROJECT_ROOT / "src" / "data" / "03_feature_engineering"
    with _isolated_step_imports(step03_dir):
        step03_models = _load_module("models", step03_dir / "models.py")
        fe_module = _load_module("feature_engineer", step03_dir / "feature_engineer.py")

        monkeypatch.setattr(fe_module.storage, "Client", lambda: fake_storage_client)

        fe_config = step03_models.FeatureEngineeringConfig(
            input_artifact_name="housing_data_processed:latest",
            gcs_input_path="data/02-processed/housing_processed.parquet",
            gcs_output_path="data/03-features/housing_features.parquet",
            gcs_pipeline_output_path="data/03-features/preprocessing_pipeline.pkl",
            artifact_name="housing_features",
            bucket_name="test-bucket",
            wandb_project="test-project",
            n_clusters=2,
            gamma=0.1,
            random_state=42,
        )
        engineer = fe_module.FeatureEngineer(fe_config)
        fe_output = engineer.run(optimize_hyperparams=False)

    assert "data/03-features/housing_features.parquet" in fake_bucket.blobs
    assert "data/03-features/preprocessing_pipeline.pkl" in fake_bucket.blobs
    assert fe_output["pipeline_gcs_uri"] == (
        "gs://test-bucket/data/03-features/preprocessing_pipeline.pkl"
    )

    # 2. Split engineered features the same way Step 04 does and keep raw test rows for parity.
    engineered_df = pd.read_parquet(
        io.BytesIO(fake_bucket.blobs["data/03-features/housing_features.parquet"])
    )
    train_df, test_df = train_test_split(engineered_df, test_size=0.2, random_state=42)
    raw_test_features = raw_df.loc[test_df.index].drop(columns=["median_house_value"])

    for gcs_path, frame in (
        ("data/04-split/train/train.parquet", train_df),
        ("data/04-split/test/test.parquet", test_df),
    ):
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False)
        fake_bucket.blobs[gcs_path] = buf.getvalue()

    # 3. Run Step 07 (RegistrationWorkflow) with mocked W&B and MLflow.
    best_params_path = tmp_path / "best_params.yaml"
    best_params_path.write_text(
        yaml.safe_dump(
            {
                "sweep_id": "test-sweep",
                "best_run_id": "test-run",
                "best_run_name": "test-run-name",
                "model_type": "RandomForest",
                "hyperparameters": {
                    "n_estimators": 25,
                    "max_depth": 10,
                    "min_samples_split": 4,
                    "min_samples_leaf": 2,
                    "max_features": "log2",
                    "random_state": 42,
                },
                "metrics": {"mape": 15.0},
                "sweep_url": "https://example.invalid/sweep",
            }
        ),
        encoding="utf-8",
    )

    logged_mlflow_models: list[object] = []

    step07_dir = PROJECT_ROOT / "src" / "model" / "07_registration"
    monkeypatch.chdir(tmp_path)
    with _isolated_step_imports(step07_dir):
        step07_models = _load_module("models", step07_dir / "models.py")
        step07_utils = _load_module("utils", step07_dir / "utils.py")
        step07_main = _load_module("main", step07_dir / "main.py")

        monkeypatch.setattr(step07_utils.storage, "Client", lambda: fake_storage_client)
        monkeypatch.setattr(step07_main.wandb, "init", lambda **kwargs: MagicMock())
        monkeypatch.setattr(step07_main.wandb, "log", lambda *args, **kwargs: None)
        monkeypatch.setattr(step07_main.wandb, "Image", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            step07_main.mlflow,
            "active_run",
            lambda: SimpleNamespace(info=SimpleNamespace(run_id="run-123")),
        )
        monkeypatch.setattr(step07_main.mlflow, "log_param", lambda *args, **kwargs: None)
        monkeypatch.setattr(step07_main.mlflow, "log_params", lambda *args, **kwargs: None)
        monkeypatch.setattr(step07_main.mlflow, "log_metrics", lambda *args, **kwargs: None)
        monkeypatch.setattr(step07_main.mlflow, "log_artifact", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            step07_main.mlflow.sklearn,
            "log_model",
            lambda model, artifact_path: logged_mlflow_models.append(model),
        )

        fake_mlflow_client = MagicMock()
        fake_mlflow_client.create_model_version.return_value = SimpleNamespace(version="1")
        monkeypatch.setattr(step07_main, "MlflowClient", lambda: fake_mlflow_client)
        monkeypatch.setattr(
            step07_main,
            "create_feature_importance_plot",
            lambda **kwargs: None,
        )

        # Redirect configs/model_config.yaml output into tmp_path so repo stays clean.
        original_open = Path.open

        def _guarded_open(self: Path, *args, **kwargs):
            if self.name == "model_config.yaml" and self.parent.name == "configs":
                redirected = tmp_path / "configs" / "model_config.yaml"
                redirected.parent.mkdir(parents=True, exist_ok=True)
                return original_open(redirected, *args, **kwargs)
            return original_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", _guarded_open)

        reg_config = step07_models.RegistrationRuntimeConfig(
            bucket_name="test-bucket",
            gcs_train_path="data/04-split/train/train.parquet",
            gcs_test_path="data/04-split/test/test.parquet",
            gcs_preprocessing_pipeline_path="data/03-features/preprocessing_pipeline.pkl",
            best_params_path=str(best_params_path),
            registered_model_name="housing_price_model",
            model_stage="Staging",
            wandb_project="test-project",
        )
        workflow = step07_main.RegistrationWorkflow(config=reg_config)
        workflow.run()

    # Verify all three Step 07 destinations received a bundled Pipeline.
    assert len(logged_mlflow_models) == 1
    assert isinstance(logged_mlflow_models[0], Pipeline)
    assert set(logged_mlflow_models[0].named_steps) == {"preprocessing", "model"}

    local_model_path = tmp_path / "models" / "trained" / "housing_price_model.pkl"
    assert local_model_path.exists()
    assert "models/07-registration/housing_price_model.pkl" in fake_bucket.blobs

    # 4. Load the registered artifact in the API's ModelLoader and verify exact parity.
    loader = ModelLoader(local_model_path=str(local_model_path))
    loaded_pipeline = loader.load_model()

    expected_training_preds = loaded_pipeline.named_steps["model"].predict(
        test_df.drop(columns=["median_house_value"])
    )
    served_preds = loader.predict(raw_test_features)

    np.testing.assert_allclose(served_preds, expected_training_preds, rtol=1e-6)
