"""
Model loader for loading trained models from MLflow, GCS or local filesystem.
"""

import io
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd

from app.core.features import RAW_REQUIRED_FEATURES, validate_serving_pipeline

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading bundled ML pipelines from various sources."""

    def __init__(
        self,
        local_model_path: Optional[str] = None,
        gcs_bucket: Optional[str] = None,
        gcs_model_path: Optional[str] = None,
        mlflow_model_name: Optional[str] = None,
        mlflow_model_stage: Optional[str] = None,
        mlflow_tracking_uri: Optional[str] = None,
    ):
        """
        Initialize model loader.

        Args:
            local_model_path: Path to local model file
            gcs_bucket: GCS bucket name
            gcs_model_path: Path to model in GCS bucket
            mlflow_model_name: Name of registered model in MLflow
            mlflow_model_stage: Model stage (Staging/Production/None)
            mlflow_tracking_uri: MLflow tracking server URI
        """
        self.local_model_path = local_model_path
        self.gcs_bucket = gcs_bucket
        self.gcs_model_path = gcs_model_path
        self.mlflow_model_name = mlflow_model_name
        self.mlflow_model_stage = mlflow_model_stage
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self._model: Optional[Any] = None
        self._model_version: str = "unknown"

    def load_from_local(self, model_path: str) -> Any:
        """
        Load serving pipeline from local filesystem.

        Args:
            model_path: Path to the serialized pipeline file

        Returns:
            Loaded sklearn Pipeline object

        Raises:
            FileNotFoundError: If model file doesn't exist
            ValueError: If artifact is a bare estimator without preprocessing
            Exception: If model loading fails
        """
        model_file = Path(model_path)

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        logger.info(f"Loading model from local path: {model_path}")

        try:
            model = joblib.load(model_file)
            model = validate_serving_pipeline(model)

            self._model_version = model_file.stem
            logger.info(f"Model loaded successfully: {self._model_version}")
            return model

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {str(e)}")
            raise Exception(f"Model loading failed: {str(e)}") from e

    def load_from_gcs(self, bucket_name: str, blob_path: str) -> Any:
        """
        Load serving pipeline from Google Cloud Storage.

        Args:
            bucket_name: GCS bucket name
            blob_path: Path to model blob in bucket

        Returns:
            Loaded sklearn Pipeline object

        Raises:
            ImportError: If google-cloud-storage is not installed
            ValueError: If artifact is a bare estimator without preprocessing
            Exception: If model loading fails
        """
        try:
            from google.cloud import storage
        except ImportError:
            raise ImportError(
                "google-cloud-storage is required for GCS loading. "
                "Install with: pip install google-cloud-storage"
            )

        logger.info(f"Loading model from GCS: gs://{bucket_name}/{blob_path}")

        try:
            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_path)

            model_bytes = blob.download_as_bytes()
            model = joblib.load(io.BytesIO(model_bytes))
            model = validate_serving_pipeline(model)

            self._model_version = Path(blob_path).stem
            logger.info(f"Model loaded successfully from GCS: {self._model_version}")
            return model

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to load model from GCS: {str(e)}")
            raise Exception(f"GCS model loading failed: {str(e)}") from e

    def load_from_mlflow(
        self, model_name: str, stage: Optional[str] = None, tracking_uri: Optional[str] = None
    ) -> Any:
        """
        Load serving pipeline from MLflow Model Registry.

        Args:
            model_name: Name of registered model
            stage: Model stage (Staging/Production/None for latest version)
            tracking_uri: MLflow tracking server URI

        Returns:
            Loaded sklearn Pipeline object

        Raises:
            ImportError: If mlflow is not installed
            ValueError: If artifact is a bare estimator without preprocessing
            Exception: If model loading fails
        """
        try:
            import mlflow
            import mlflow.sklearn
            from mlflow.exceptions import MlflowException
        except ImportError:
            raise ImportError(
                "mlflow is required for MLflow model loading. Install with: pip install mlflow"
            )

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            logger.info(f"MLflow tracking URI: {tracking_uri}")
        else:
            logger.info("Using default MLflow tracking URI")

        try:
            if stage:
                alias = stage.strip().lower().replace(" ", "_")
                from mlflow.tracking import MlflowClient

                client = MlflowClient()
                try:
                    # Load by number: the alias can move while this process keeps serving.
                    aliased = client.get_model_version_by_alias(name=model_name, alias=alias)
                    model_uri = f"models:/{model_name}/{aliased.version}"
                    logger.info(f"MLflow alias '{alias}' points to {model_uri}")
                except MlflowException:
                    model_uri = f"models:/{model_name}/{stage}"
                    logger.info(
                        "Alias '%s' not found for model '%s', falling back to legacy stage URI: %s",
                        alias,
                        model_name,
                        model_uri,
                    )
            else:
                from mlflow.tracking import MlflowClient

                client = MlflowClient()
                alias_version = None
                alias_used = None

                for candidate_alias in ("production", "staging"):
                    try:
                        alias_version = client.get_model_version_by_alias(
                            name=model_name,
                            alias=candidate_alias,
                        )
                        alias_used = candidate_alias
                        break
                    except MlflowException:
                        continue

                if alias_version is not None:
                    model_uri = f"models:/{model_name}/{alias_version.version}"
                    logger.info(
                        "Loading model from MLflow alias '%s': %s",
                        alias_used,
                        model_uri,
                    )
                else:
                    all_versions = client.search_model_versions(f"name='{model_name}'")
                    if not all_versions:
                        raise Exception(f"No versions found for model: {model_name}")
                    latest_version = max(all_versions, key=lambda version: int(version.version))
                    model_uri = f"models:/{model_name}/{latest_version.version}"
                    logger.info("Loading latest MLflow model version: %s", model_uri)

            model = mlflow.sklearn.load_model(model_uri)
            model = validate_serving_pipeline(model)

            self._model_version = model_uri
            logger.info(f"Model loaded successfully from MLflow: {self._model_version}")

            return model

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to load model from MLflow: {str(e)}")
            raise Exception(f"MLflow model loading failed: {str(e)}") from e

    def load_model(self) -> Any:
        """
        Load model using configured settings.
        Priority: MLflow > GCS > Local

        Returns:
            Loaded sklearn Pipeline object

        Raises:
            ValueError: If no model path is configured or artifact is invalid
            Exception: If all loading attempts fail
        """
        if self._model is not None:
            logger.info("Returning cached model")
            return self._model

        # Try MLflow first if configured
        if self.mlflow_model_name:
            try:
                self._model = self.load_from_mlflow(
                    self.mlflow_model_name, self.mlflow_model_stage, self.mlflow_tracking_uri
                )
                return self._model
            except Exception as e:
                logger.warning(f"MLflow loading failed, trying GCS: {str(e)}")

        # Try GCS if configured
        if self.gcs_bucket and self.gcs_model_path:
            try:
                self._model = self.load_from_gcs(self.gcs_bucket, self.gcs_model_path)
                return self._model
            except Exception as e:
                logger.warning(f"GCS loading failed, trying local: {str(e)}")

        # Fallback to local
        if self.local_model_path:
            try:
                self._model = self.load_from_local(self.local_model_path)
                return self._model
            except Exception as e:
                logger.error(f"Local loading failed: {str(e)}")
                raise

        raise ValueError(
            "No model path configured. Set either mlflow_model_name, "
            "gcs_bucket + gcs_model_path, or local_model_path"
        )

    def predict(self, features: Any) -> Any:
        """
        Make predictions using loaded serving pipeline.

        Passes raw features directly to the bundled preprocessing + model pipeline.

        Args:
            features: Input features (DataFrame or records with raw features)

        Returns:
            Model predictions

        Raises:
            RuntimeError: If model is not loaded
            ValueError: If required raw columns are missing
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if not isinstance(features, pd.DataFrame):
            features = pd.DataFrame(features)

        missing_cols = set(RAW_REQUIRED_FEATURES) - set(features.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

        return self._model.predict(features[RAW_REQUIRED_FEATURES])

    @property
    def model_version(self) -> str:
        """Get the loaded model version."""
        return self._model_version

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
