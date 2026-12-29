# MLOps Pipeline - Housing Price Prediction

**Status**:  Production Ready | **Model Version**: 5 | **MAPE**: 20.40%

Complete end-to-end MLOps pipeline for California housing price prediction with MLflow for tracking, search results, model registry and serving logs.

---

##  Quick Start

```bash
# Install UV package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch.git
cd mlops-hand-on-ML-and-pytorch/cap2-end_to_end

# Install dependencies
uv sync --extra dev --extra api --extra streamlit

# Configure environment
cp .env.example .env
# Edit .env with your credentials

# Run complete pipeline
uv run python main.py

# Run through MLflow entrypoint
uv run mlflow run . --env-manager local
```

---

##  Pipeline Results

### Best Model Performance
```yaml
Algorithm: Random Forest Regressor
MAPE: 20.40%              # Mean prediction error
R²: 0.7834                 # Explains 78% of variance
RMSE: 53,277              # Root mean squared error
Within 10%: 36.2%         # Predictions within ±10%
Dataset: 20,640 samples (16,512 train / 4,128 test)
Features: 14 (8 numerical + 5 categorical + 1 engineered)
```

### Pipeline Execution
- **Total Time**: 8.6 minutes (515.92 seconds)
- **All Steps**:  Completed successfully
- **Optimization**: Bayesian (5 runs, not GridSearch)
- **Tracking**: MLflow + Weights & Biases

---

##  Architecture

### Pipeline Steps

```
01. Download Data         → Fetch from GCS bucket
02. Preprocessing         → Handle missing values, outliers
03. Feature Engineering   → Create cluster labels, encode categories
04. Data Segregation      → 80/20 train/test split
05. Model Selection       → Compare 5 algorithms
06. Hyperparameter Sweep  → Optuna search, one MLflow run per trial
07. Model Registration    → MLflow Model Registry + local save
```

### Project Structure
```
cap2-end_to_end/
 main.py                      # Pipeline orchestrator
 config.yaml                  # Central configuration
 configs/
    model_config.yaml       # Generated model metadata
 src/
    data/                   # Data processing steps (01-04)
    model/                  # Model steps (05-07)
 api/                        # FastAPI prediction service
 models/trained/             # Saved models
 tests/                      # Unit and integration tests
 .github/workflows/          # CI/CD pipelines
```

---

##  Configuration

### Environment Variables (.env)

```bash
# Google Cloud Platform
GCS_BUCKET_NAME=your-gcs-bucket
GCP_PROJECT_ID=your-project-id
GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json

# MLflow (empty: local SQLite file, mlflow.db)
MLFLOW_TRACKING_URI=
```

** Security**: Never commit `.env` files to Git!

### Model Configuration (configs/model_config.yaml)

Auto-generated after training with:
- Model name, version, stage
- All 14 feature columns
- Complete hyperparameters
- Performance metrics
- MLflow Run ID and Model URI
- Sweep ID for traceability

---

##  Usage

### Run Complete Pipeline
```bash
# All 7 steps with 5 sweep runs
uv run python main.py

# Specific steps only
uv run python main.py main.execute_steps='["06_sweep","07_registration"]'

# More sweep runs for better optimization
uv run python main.py main.execute_steps='["06_sweep"]' sweep.sweep_count=20
```

### Use Trained Model

```python
import mlflow
import joblib

# Option 1: Load from MLflow Registry
model = mlflow.pyfunc.load_model("models:/housing_price_model/5")

# Option 2: Load from local file
model = joblib.load("src/model/07_registration/models/trained/housing_price_model.pkl")

# Make predictions
predictions = model.predict(X_new)
```

### Start API Server

```bash
cd api
uv run --extra api python main.py

# Test prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"longitude":-122.23,"latitude":37.88,"housing_median_age":41,...}'
```

---

##  Features

### Data Processing
-  Missing value imputation (median strategy)
-  Outlier detection and handling
-  Feature scaling and normalization
-  One-hot encoding for categorical variables
-  K-Means clustering for location features

### Model Training
-  5 algorithm comparison (Random Forest, Gradient Boosting, etc.)
-  Bayesian hyperparameter optimization with Optuna
-  Business metrics (MAPE, Within-X%)
-  MLflow experiment tracking
-  Automatic model versioning

### MLOps Best Practices
-  Reproducible pipelines (Hydra configuration)
-  Experiment tracking (MLflow)
-  Model registry (MLflow)
-  CI/CD with GitHub Actions
-  FastAPI REST API
-  Docker containerization
-  Cloud deployment ready (GCP Cloud Run/Cloud Functions)

---

##  Hyperparameter Optimization

### Sweep Configuration
```yaml
Sampler: Optuna TPE (seeded)
Metric: wMAPE (minimize), 3-fold cross-validation on the training split
Pruner: median, checked after each fold

Parameters:
  n_estimators: [50-500]
  max_depth: [5-30]
  min_samples_split: [2-20]
  min_samples_leaf: [1-10]
  max_features: ['sqrt', 'log2']
```

Candidates never see the test split. The winner is refitted on the full training split and
measured on test once. Each trial is a nested MLflow run under `06_sweep`.

---

##  Model Details

### Feature Engineering
```python
Numerical Features (8):
- longitude, latitude
- housing_median_age
- total_rooms, total_bedrooms
- population, households
- median_income

Categorical Features (5):
- ocean_proximity_<1H OCEAN
- ocean_proximity_INLAND
- ocean_proximity_ISLAND
- ocean_proximity_NEAR BAY
- ocean_proximity_NEAR OCEAN

Engineered Features (1):
- cluster_label (K-Means with n_clusters=2)
```

### Best Hyperparameters
```yaml
n_estimators: 128
max_depth: 23
min_samples_split: 9
min_samples_leaf: 9
max_features: log2
random_state: 42
```

---

##  Deployment

### Docker
```bash
# Build image
docker build -t housing-price-api -f api/Dockerfile .

# Run container
docker run -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=./mlruns \
  housing-price-api
```

### Google Cloud Platform

#### Cloud Run (Recommended)
```bash
# Build the image, then deploy to Cloud Run
# From the project root
gcloud builds submit --config cloudbuild.yaml \
  --substitutions _DOCKERFILE=api/Dockerfile,_IMAGE=gcr.io/PROJECT_ID/housing-api:latest .

gcloud run deploy housing-price-api \
  --image gcr.io/PROJECT_ID/housing-api:latest \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

#### Cloud Functions
```bash
# Deploy prediction function
gcloud functions deploy predict_housing_price \
  --runtime python312 \
  --trigger-http \
  --allow-unauthenticated \
  --entry-point predict \
  --source api/
```

See `api/DEPLOYMENT_CLOUD_FUNCTIONS.md` for detailed instructions.

---

##  Monitoring & Tracking

### MLflow UI
```bash
# Start MLflow server
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Navigate to: http://localhost:5000
# View: Experiments, runs, models, metrics
```

### What is in MLflow
- `end_to_end_pipeline`: one parent run per execution, one child per step
- `06_sweep`: one nested run per trial, with parameters and per-fold scores
- `housing-api-predictions`: serving metrics, when the API has `MLFLOW_TRACKING_URI`

### Model Registry
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
model = client.get_registered_model("housing_price_model")
print(f"Latest version: {model.latest_versions[0].version}")
print(f"Stage: {model.latest_versions[0].current_stage}")
```

---

##  Testing

### Run Tests
```bash
# Install test dependencies
uv sync --extra dev --extra api

# Run all tests with coverage
uv run pytest tests/ -v --cov=src --cov-report=term-missing

# Run API tests
uv run --extra api pytest api/tests/ -v
```

### CI/CD
GitHub Actions workflows in `.github/workflows/`:
- `mlops-complete-pipeline.yml` - Quality gate + pipeline manual 01-07 + promotion opcional
- `mlops-model-monitoring.yml` - Drift monitoring semanal/manual (PSI)
- Actions modernas (`checkout@v6`, `setup-uv@v7`, `auth@v3`)

---

##  Security

### Exposed API Key Incident (January 13, 2026)

** CRITICAL**: A W&B API key was exposed in Git history. Actions taken:

 **Completed**:
1. Key removed from all files
2. Git history rewritten (all commits cleaned)
3. Comprehensive .gitignore created
4. Local repository verified clean

⏳ **REQUIRED - DO NOW**:
1. **Revoke old key**: https://wandb.ai/settings → API keys → Revoke `d9eeb1a...`
2. **Force push to GitHub**:
   ```bash
   cd /Users/carlosdaniel/Documents/Projects/Personal_Projects/mlops-hand-on-ML-and-pytorch
   git push origin --force --all
   git push origin --force --tags
   ```
3. **Delete the GitHub secret** `WANDB_API_KEY`: the pipeline no longer uses W&B

**Why urgent**: Old key is still active and can be used until revoked!

### Prevention
-  `.gitignore` blocks `.env`, credentials, API keys
-  GitHub Actions uses secrets (not hardcoded)
-  GitGuardian monitors for exposed secrets
-  Consider adding `git-secrets` pre-commit hook

---

##  Documentation

### Key Files
- `README.md` (this file) - Complete project documentation
- `config.yaml` - Pipeline configuration
- `configs/model_config.yaml` - Auto-generated model metadata
- `scripts/promote_model.py` - Guarded MLflow stage promotion (Staging -> Production)
- `scripts/monitor_drift.py` - PSI-based drift report from GCS datasets
- `api/README.md` - API usage guide
- `.env.example` - Environment template

### External Resources
- **Optuna Docs**: https://optuna.readthedocs.io/
- **MLflow Docs**: https://mlflow.org/docs/latest/
- **Hydra Config**: https://hydra.cc/
- **FastAPI**: https://fastapi.tiangolo.com/

---

##  Contributing

### Development Setup
```bash
# Install dependencies (dev extras)
uv sync --extra dev --extra api

# Install pre-commit hooks (recommended)
pre-commit install

# Run lint + format check
uv run ruff check src tests api streamlit_app
uv run ruff format --check src tests api streamlit_app

# Run type checking
uv run mypy src/
```

### Branch Strategy
- `master` - Production-ready code
- `cap2-end_to_end` - Current development
- Feature branches - `feature/your-feature-name`

---

##  Troubleshooting

### Model Not Loading
```python
# If MLflow model fails, use local file
import joblib
model_path = "src/model/07_registration/models/trained/housing_price_model.pkl"
model = joblib.load(model_path)
```

### GCS Permission Denied
```bash
# Authenticate with service account
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json
gcloud auth activate-service-account --key-file=$GOOGLE_APPLICATION_CREDENTIALS
```

---

##  Support

- **Issues**: https://github.com/carlosjimenez88M/mlops-hand-on-ML-and-pytorch/issues
- **Email**: danieljimenez88m@gmail.com

---

##  License

This project is licensed under the MIT License.

---

##  Acknowledgments

- **Dataset**: California Housing Prices (Scikit-learn)
- **Tools**: MLflow, Weights & Biases, Hydra, FastAPI
- **Cloud**: Google Cloud Platform
- **CI/CD**: GitHub Actions

---

**Built with  using MLOps best practices**

**Last Updated**: January 13, 2026 | **Model Version**: 5 | **Status**: Production Ready 
