"""Parity, artifact validation, and configuration tests for serving."""

from __future__ import annotations

import io
import pickle
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from app.core.config import Settings
from app.core.features import (
    RAW_REQUIRED_FEATURES,
    build_preprocessing,
    build_serving_pipeline,
)
from app.core.model_loader import ModelLoader
from app.main import app
from app.routers import predict
from fastapi import status
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def _make_housing_dataset(n_rows: int = 300, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a deterministic synthetic California Housing-like dataset."""
    rng = np.random.default_rng(seed)
    categories = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

    latitude = rng.uniform(32.5, 41.5, n_rows)
    longitude = rng.uniform(-124.0, -114.5, n_rows)
    housing_median_age = rng.integers(1, 52, n_rows).astype(float)
    total_rooms = rng.uniform(50.0, 5000.0, n_rows)
    total_bedrooms = np.maximum(10.0, total_rooms * rng.uniform(0.15, 0.3, n_rows))
    population = rng.uniform(100.0, 3500.0, n_rows)
    households = np.maximum(20.0, population * rng.uniform(0.25, 0.5, n_rows))
    median_income = rng.uniform(1.0, 12.0, n_rows)
    ocean_proximity = rng.choice(categories, size=n_rows)

    # Ensure every category appears at least once so all 5 one-hot columns exist.
    for idx, category in enumerate(categories):
        ocean_proximity[idx] = category

    # Target strongly depends on median_income and total_rooms so unscaled inputs break it.
    price = (
        60_000.0
        + 32_000.0 * median_income
        + 45.0 * total_rooms
        - 18_000.0 * (ocean_proximity == "INLAND").astype(float)
        + rng.normal(0.0, 8_000.0, n_rows)
    )

    X = pd.DataFrame(
        {
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income,
            "ocean_proximity": ocean_proximity,
        }
    )
    y = pd.Series(np.maximum(25_000.0, price), name="median_house_value")
    return X, y


def _fit_bundled_pipeline(
    X_raw: pd.DataFrame, y: pd.Series
) -> tuple[object, pd.DataFrame, np.ndarray]:
    """Fit shared preprocessing and RandomForest model and bundle into one Pipeline."""
    preprocessing = build_preprocessing(n_clusters=2, random_state=42)
    X_transformed = preprocessing.fit_transform(X_raw)

    X_train, X_test, y_train, _ = train_test_split(X_transformed, y, test_size=0.2, random_state=42)
    X_test_raw = X_raw.loc[X_test.index].reset_index(drop=True)

    model = RandomForestRegressor(n_estimators=40, max_depth=12, random_state=42)
    model.fit(X_train, y_train)
    training_predictions = model.predict(X_test)

    serving_pipeline = build_serving_pipeline(preprocessing=preprocessing, model=model)
    return serving_pipeline, X_test_raw, training_predictions


@pytest.mark.parametrize("serializer", ["pickle", "joblib"])
def test_serving_reproduces_training_predictions(tmp_path: Path, serializer: str):
    """Served predictions through ModelLoader and /api/v1/predict match training exactly."""
    X_raw, y = _make_housing_dataset()
    serving_pipeline, X_test_raw, expected = _fit_bundled_pipeline(X_raw, y)

    artifact_path = tmp_path / f"housing_price_model.{serializer}"
    if serializer == "pickle":
        with artifact_path.open("wb") as file:
            pickle.dump(serving_pipeline, file)
    else:
        joblib.dump(serving_pipeline, artifact_path)

    loader = ModelLoader(local_model_path=str(artifact_path))
    loader.load_model()

    # Direct ModelLoader parity check.
    served = loader.predict(X_test_raw)
    np.testing.assert_allclose(served, expected, rtol=1e-6)

    # Full HTTP /api/v1/predict parity check using the real ModelLoader.
    previous_router_loader = predict.model_loader
    previous_state_loader = getattr(app.state, "model_loader", None)
    try:
        predict.set_model_loader(loader)
        app.state.model_loader = loader
        with TestClient(app) as test_client:
            payload = {"instances": X_test_raw.to_dict(orient="records")}
            response = test_client.post("/api/v1/predict", json=payload)

        assert response.status_code == status.HTTP_200_OK
        http_preds = np.array([item["predicted_price"] for item in response.json()["predictions"]])
        np.testing.assert_allclose(http_preds, expected, rtol=1e-6)
    finally:
        predict.set_model_loader(previous_router_loader)
        app.state.model_loader = previous_state_loader

    # Confirm the unscaled path (old HousingPreprocessor behavior) fails parity.
    bare_model = serving_pipeline.named_steps["model"]
    unscaled = X_test_raw.copy()
    for category in ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]:
        unscaled[f"ocean_proximity_{category}"] = (unscaled["ocean_proximity"] == category).astype(
            float
        )
    unscaled["cluster_label"] = 0.0
    unscaled_features = unscaled[list(bare_model.feature_names_in_)]
    unscaled_preds = bare_model.predict(unscaled_features)
    assert not np.allclose(unscaled_preds, expected, rtol=1e-2)


def test_serving_remains_sensitive_to_total_rooms(tmp_path: Path):
    """Changing total_rooms changes the served prediction once inputs are scaled."""
    X_raw, y = _make_housing_dataset()
    serving_pipeline, _, _ = _fit_bundled_pipeline(X_raw, y)

    artifact_path = tmp_path / "housing_price_model.pkl"
    with artifact_path.open("wb") as file:
        pickle.dump(serving_pipeline, file)

    loader = ModelLoader(local_model_path=str(artifact_path))
    loader.load_model()

    base_house = {
        "longitude": -122.23,
        "latitude": 37.88,
        "housing_median_age": 41.0,
        "total_rooms": 3500.0,
        "total_bedrooms": 600.0,
        "population": 1200.0,
        "households": 400.0,
        "median_income": 6.0,
        "ocean_proximity": "NEAR BAY",
    }
    df = pd.DataFrame([base_house, {**base_house, "total_rooms": 100.0}])
    preds = loader.predict(df)

    assert preds[0] != preds[1]
    assert preds[0] > preds[1]


def test_model_loader_rejects_bare_estimator_local(tmp_path: Path):
    """Loading a bare estimator without bundled preprocessing raises ValueError."""
    bare_model = RandomForestRegressor(n_estimators=5, random_state=42)
    bare_model.fit(np.zeros((10, 14)), np.arange(10, dtype=float))

    bare_path = tmp_path / "bare_model.pkl"
    with bare_path.open("wb") as file:
        pickle.dump(bare_model, file)

    loader = ModelLoader(local_model_path=str(bare_path))
    with pytest.raises(ValueError, match="bare estimator without bundled preprocessing"):
        loader.load_model()


def test_model_loader_rejects_bare_estimator_gcs():
    """Loading a bare estimator from GCS also raises ValueError."""
    bare_model = RandomForestRegressor(n_estimators=5, random_state=42)
    bare_model.fit(np.zeros((10, 14)), np.arange(10, dtype=float))

    buffer = io.BytesIO()
    pickle.dump(bare_model, buffer)

    mock_blob = MagicMock()
    mock_blob.download_as_bytes.return_value = buffer.getvalue()
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    loader = ModelLoader(gcs_bucket="test-bucket", gcs_model_path="models/bare.pkl")
    with patch("google.cloud.storage.Client", return_value=mock_client):
        with pytest.raises(ValueError, match="bare estimator without bundled preprocessing"):
            loader.load_from_gcs("test-bucket", "models/bare.pkl")


def test_model_loader_rejects_missing_raw_columns(tmp_path: Path):
    """Predicting without a required raw feature raises ValueError."""
    X_raw, y = _make_housing_dataset(n_rows=100)
    serving_pipeline, X_test_raw, _ = _fit_bundled_pipeline(X_raw, y)

    artifact_path = tmp_path / "housing_price_model.pkl"
    with artifact_path.open("wb") as file:
        pickle.dump(serving_pipeline, file)

    loader = ModelLoader(local_model_path=str(artifact_path))
    loader.load_model()

    incomplete = X_test_raw.drop(columns=[RAW_REQUIRED_FEATURES[0]])
    with pytest.raises(ValueError, match="Missing required columns"):
        loader.predict(incomplete)


def test_gcs_bucket_env_var_and_deploy_manifests(monkeypatch: pytest.MonkeyPatch):
    """API reads GCS_BUCKET (with GCS_BUCKET_NAME fallback) and deploy files pass GCS_BUCKET."""
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
    assert Settings(_env_file=None).GCS_BUCKET == ""

    monkeypatch.setenv("GCS_BUCKET_NAME", "legacy-bucket")
    assert Settings(_env_file=None).GCS_BUCKET == "legacy-bucket"

    monkeypatch.setenv("GCS_BUCKET", "primary-bucket")
    assert Settings(_env_file=None).GCS_BUCKET == "primary-bucket"

    api_root = Path(__file__).resolve().parent.parent
    deploy_script = (api_root / "deploy_to_cloudrun.sh").read_text(encoding="utf-8")
    assert re.search(r"--set-env-vars\s+\"[^\"]*GCS_BUCKET=\$\{GCS_BUCKET\}", deploy_script)
    assert not re.search(r"--set-env-vars\s+\"[^\"]*GCS_BUCKET_NAME=", deploy_script)

    cloudrun_config = yaml.safe_load((api_root / "cloudrun.yaml").read_text(encoding="utf-8"))
    env_entries = cloudrun_config["spec"]["template"]["spec"]["containers"][0]["env"]
    env_names = {entry["name"] for entry in env_entries}
    assert "GCS_BUCKET" in env_names
    assert "GCS_BUCKET_NAME" not in env_names
