"""
FastAPI application for housing price prediction.
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import Settings
from app.core.model_loader import ModelLoader
from app.core.prediction_logger import PredictionLogger
from app.models.schemas import HealthResponse
from app.routers import predict

# Configure logging
try:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.utils.colored_logger import setup_colored_logger

    setup_colored_logger()
    logger = logging.getLogger(__name__)
except (ImportError, Exception):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)

# Initialize settings
settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifecycle manager for the FastAPI application.
    Loads the model on startup and cleans up on shutdown.
    """
    logger.info("Starting up API...")

    # Initialize prediction logger
    prediction_logger = PredictionLogger(
        tracking_uri=settings.MLFLOW_TRACKING_URI,
        experiment=settings.MLFLOW_PREDICTION_EXPERIMENT,
    )
    predict.set_prediction_logger(prediction_logger)

    # Respect pre-injected model loader (useful for tests with mocks).
    preloaded_model_loader = getattr(app.state, "model_loader", None)
    if preloaded_model_loader is not None and getattr(preloaded_model_loader, "is_loaded", False):
        logger.info("Using preloaded model loader from app state")
        predict.set_model_loader(preloaded_model_loader)
        yield
        logger.info("Shutting down API...")
        prediction_logger.close()
        return

    # Initialize model loader
    model_loader = ModelLoader(
        local_model_path=settings.LOCAL_MODEL_PATH,
        gcs_bucket=settings.GCS_BUCKET if settings.GCS_BUCKET else None,
        gcs_model_path=settings.GCS_MODEL_PATH if settings.GCS_BUCKET else None,
        mlflow_model_name=settings.MLFLOW_MODEL_NAME if settings.MLFLOW_MODEL_NAME else None,
        mlflow_model_stage=settings.MLFLOW_MODEL_STAGE,
        mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI if settings.MLFLOW_TRACKING_URI else None,
    )

    # Load model
    try:
        logger.info("Loading model...")
        model_loader.load_model()
        logger.info(f"Model loaded successfully: {model_loader.model_version}")
        prediction_logger.set_model_version(model_loader.model_version)

        # Set model loader in router
        predict.set_model_loader(model_loader)

        # Store in app state
        app.state.model_loader = model_loader

    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("API will start but predictions will fail")

    yield

    # Cleanup on shutdown
    logger.info("Shutting down API...")
    prediction_logger.close()


# Create FastAPI application
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="API for predicting California housing prices",
    lifespan=lifespan,
)

# Configure CORS - Restricted for production security
# For development: Use ["http://localhost:3000", "http://localhost:8080"]
# For production: Add your actual domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
    max_age=3600,
)

# Include routers
app.include_router(predict.router)


@app.get(
    "/",
    response_model=dict,
    tags=["root"],
    summary="Root endpoint",
    description="Returns basic API information",
)
async def root() -> dict:
    """Root endpoint providing basic API information."""
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "description": "Housing Price Prediction API",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Health check",
    description="Check API health and model status",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        HealthResponse with service status
    """
    model_loaded = False
    if hasattr(app.state, "model_loader"):
        model_loaded = app.state.model_loader.is_loaded

    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version=settings.VERSION,
    )


@app.exception_handler(Exception)
async def global_exception_handler(_request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": "An unexpected error occurred"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, reload=True)
