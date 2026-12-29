"""API Configuration"""

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Housing Price Prediction API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Model - MLflow (priority)
    MLFLOW_MODEL_NAME: str = ""
    MLFLOW_MODEL_STAGE: str = "Production"
    MLFLOW_TRACKING_URI: str = ""

    # Model - GCS (fallback; accepts GCS_BUCKET or legacy GCS_BUCKET_NAME)
    GCS_BUCKET: str = Field(
        default="",
        validation_alias=AliasChoices("GCS_BUCKET", "GCS_BUCKET_NAME"),
    )
    GCS_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Model - Local (fallback)
    LOCAL_MODEL_PATH: str = "models/trained/housing_price_model.pkl"

    # Prediction logging (needs MLFLOW_TRACKING_URI; empty name disables it)
    MLFLOW_PREDICTION_EXPERIMENT: str = "housing-api-predictions"

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
