"""Pydantic request and response schemas for the Housing Price Prediction API."""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class HousingFeatures(BaseModel):
    """Input features for housing price prediction."""

    longitude: float = Field(..., description="Longitude coordinate", ge=-180, le=180)
    latitude: float = Field(..., description="Latitude coordinate", ge=-90, le=90)
    housing_median_age: float = Field(..., description="Median age of houses", ge=0)
    total_rooms: float = Field(..., description="Total number of rooms", ge=0)
    total_bedrooms: float = Field(..., description="Total number of bedrooms", ge=0)
    population: float = Field(..., description="Block population", ge=0)
    households: float = Field(..., description="Number of households", ge=0)
    median_income: float = Field(..., description="Median income", ge=0)
    ocean_proximity: str = Field(..., description="Proximity to ocean")

    @field_validator("ocean_proximity")
    @classmethod
    def validate_ocean_proximity(cls, value: str) -> str:
        """Validate and normalize ocean proximity values."""
        valid_values = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
        normalized = value.upper()
        if normalized not in valid_values:
            raise ValueError(f"ocean_proximity must be one of: {', '.join(valid_values)}")
        return normalized

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "longitude": -122.23,
                    "latitude": 37.88,
                    "housing_median_age": 41.0,
                    "total_rooms": 880.0,
                    "total_bedrooms": 129.0,
                    "population": 322.0,
                    "households": 126.0,
                    "median_income": 8.3252,
                    "ocean_proximity": "NEAR BAY",
                }
            ]
        }
    }


class PredictionRequest(BaseModel):
    """Request model for single or batch predictions."""

    instances: List[HousingFeatures] = Field(
        ...,
        description="List of housing features for prediction",
        min_length=1,
    )


class PredictionResult(BaseModel):
    """Individual prediction result."""

    predicted_price: float = Field(..., description="Predicted median house value")
    confidence_interval: Optional[dict] = Field(
        None,
        description="Confidence interval (if available)",
    )


class PredictionResponse(BaseModel):
    """Response model for predictions."""

    predictions: List[PredictionResult] = Field(..., description="List of predictions")
    model_version: str = Field(..., description="Model version used")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "predictions": [
                        {
                            "predicted_price": 405361.77,
                            "confidence_interval": None,
                        }
                    ],
                    "model_version": "housing_price_model",
                }
            ]
        }
    }


class ErrorResponse(BaseModel):
    """Error response body for 4xx/5xx responses."""

    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool
    version: str
