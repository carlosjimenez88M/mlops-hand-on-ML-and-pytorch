"""The digest step 04 records must match the one later steps compute from the stored file."""

import io
from unittest.mock import MagicMock

import mlflow
import numpy as np
import pandas as pd
from test_preprocessing_parity import PROJECT_ROOT, _isolated_step_imports, _load_module


def test_split_digest_survives_the_round_trip_to_parquet(monkeypatch):
    step_dir = PROJECT_ROOT / "src" / "data" / "04_segregation"
    with _isolated_step_imports(step_dir):
        models = _load_module("models", step_dir / "models.py")
        segregator_module = _load_module("segregator", step_dir / "segregator.py")
    monkeypatch.setattr(segregator_module.storage, "Client", MagicMock())

    config = models.SegregationConfig(
        input_artifact_name="features",
        gcs_input_path="in.parquet",
        gcs_train_output_path="train.parquet",
        gcs_test_output_path="test.parquet",
        artifact_root="housing_data",
        bucket_name="bucket",
    )
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=200), "median_house_value": rng.normal(size=200)})

    for split in segregator_module.DataSegregator(config).split_data(frame):
        # The same write as upload_to_gcs, which drops the index.
        stored = io.BytesIO(split.to_parquet(index=False, engine="pyarrow"))
        read_back = pd.read_parquet(stored)
        assert mlflow.data.from_pandas(split).digest == mlflow.data.from_pandas(read_back).digest
