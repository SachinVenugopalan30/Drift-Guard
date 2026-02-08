# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**DriftGuard** is an MLOps Reliability Engine - a self-healing machine learning system that automatically detects data and concept drift in production and triggers automated retraining, validation, and redeployment with zero downtime.

**Core Technical Challenge:** Implementing Continuous Monitoring (CM) using statistical testing (Evidently AI) to trigger automated CI/CD workflows (GitHub Actions) for model lifecycle management.

## Tech Stack

- **Backend**: Python, FastAPI, Docker
- **Frontend**: TypeScript/JavaScript, React/Next.js
- **MLOps**: MLflow (Model Registry, Experiment Tracking), DVC (Data Version Control)
- **Monitoring**: Evidently AI (KS Test, Jensen-Shannon Distance for drift detection)
- **Infrastructure**: PostgreSQL (Feature Store/Offline), Redis (Feature Store/Online)
- **CI/CD**: GitHub Actions, AWS ECS or GCP Cloud Run
- **ML Framework**: Scikit-learn (baseline models)
- **Python Tooling**: uv (package management), ruff (linting/formatting)

## Development Commands

### Python Environment & Dependencies (uv)
```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv

# Activate virtual environment
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate  # Windows

# Install dependencies
uv pip install -r requirements.txt

# Install development dependencies
uv pip install -r requirements-dev.txt

# Add a new package
uv pip install <package-name>

# Sync dependencies
uv pip sync requirements.txt
```

### Linting & Formatting (ruff)
```bash
# Format all Python files
ruff format .

# Format specific file or directory
ruff format src/

# Check for linting issues
ruff check .

# Check and auto-fix linting issues
ruff check --fix .

# Check specific file
ruff check src/models/train.py

# Run both format and check
ruff format . && ruff check --fix .
```

### Data Version Control (DVC)
```bash
# Initialize DVC (if not already done)
dvc init

# Track large datasets
dvc add data/baseline_data.csv
dvc add data/production_data.csv

# Push data to remote storage
dvc push

# Pull data from remote storage
dvc pull

# Reproduce pipeline stages
dvc repro
```

### MLflow
```bash
# Start local MLflow server
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlflow-artifacts --host 0.0.0.0 --port 5000

# Access MLflow UI
# Navigate to http://localhost:5000
```

### Docker & Infrastructure
```bash
# Start PostgreSQL and Redis containers
docker-compose up -d

# Build FastAPI inference service
docker build -t driftguard-api:latest -f Dockerfile.api .

# Run API container locally
docker run -p 8000:8000 driftguard-api:latest

# Stop all containers
docker-compose down
```

### FastAPI Inference Service
```bash
# Run API development server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run API tests
pytest tests/test_api.py -v

# Test inference endpoint
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features": [...]}'
```

### Model Training & Testing
```bash
# Train baseline model
python scripts/train_model.py --config config/baseline.yaml

# Run model unit tests
pytest tests/test_model.py -v

# Test transformation consistency
pytest tests/test_feature_store.py::test_transformation_consistency -v
```

### Drift Monitoring Service
```bash
# Run drift detection service
python services/monitoring/drift_detector.py --reference-data data/baseline_data.csv --production-data data/production_logs.csv

# Test drift detection with simulated drift
pytest tests/test_drift_detection.py::test_drift_simulation -v

# Run monitoring service in background
python services/monitoring/drift_detector.py --daemon --check-interval 3600
```

### Frontend Dashboard
```bash
# Install dependencies
npm install
# or
yarn install

# Run development server
npm run dev
# or
yarn dev

# Build for production
npm run build

# Run production build
npm start

# Run tests
npm test
```

### Testing
```bash
# Run all tests
pytest tests/ -v

# Run specific test categories
pytest tests/test_api.py -v                    # API integration tests
pytest tests/test_model.py -v                  # Model unit tests
pytest tests/test_drift_detection.py -v        # Drift detection tests
pytest tests/test_feature_store.py -v          # Feature transformation tests
pytest tests/test_ci_pipeline.py -v            # CI/CD pipeline tests

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Architecture Overview

### System Components

1. **Data Layer**
   - Baseline dataset: Historical reference data for drift comparison
   - Production logs: Real-time inference request data stored via FastAPI
   - DVC: Version control for datasets and model artifacts
   - Feature Store: PostgreSQL (metadata/catalog) + Redis (online features)

2. **Model Training & Registry**
   - Training scripts: Scikit-learn models with feature transformation pipelines
   - MLflow: Tracks experiments, logs metrics (RMSE, MAE), stores model artifacts
   - Model Registry: Versions and stages models (Staging, Production, Archived)

3. **Inference Service (FastAPI)**
   - Loads model from MLflow Model Registry
   - Serves predictions via `/predict` endpoint
   - Asynchronously logs production data for monitoring
   - Dockerized for cloud deployment (ECS/Cloud Run)

4. **Drift Monitoring Service**
   - Uses Evidently AI for statistical drift detection
   - Compares production data distributions against baseline
   - Generates structured alerts (JSON) when drift threshold breached
   - Triggers CI/CD pipeline via webhook/API call

5. **CI/CD Pipeline (GitHub Actions)**
   - Triggered by drift alert webhook
   - Automated workflow: DVC pull � Retrain � Validate � Deploy
   - Validation gate: New model must improve 5%+ over current
   - Rolling deployment with zero downtime

6. **Observability Dashboard (Next.js/React)**
   - Real-time drift metrics visualization
   - Model version history and performance tracking
   - Traceability: Links to Git commits, DVC versions, MLflow runs
   - Alert status with gauge charts and heatmaps

### Key Workflows

**Drift Detection � Retraining � Deployment Loop:**
1. Production data logged during inference
2. Monitoring service detects drift (statistical tests)
3. Alert triggers GitHub Actions workflow
4. Pipeline retrains model with fresh data
5. Validation compares new vs. current model
6. If improved, rolling deployment updates production API
7. Dashboard reflects new model version and metrics

**Data Flow:**
```
User Request � FastAPI � Model Prediction � Response
                �
         Production Log (PostgreSQL)
                �
    Drift Monitor (Evidently AI) � Baseline Data (DVC)
                �
          Drift Alert (JSON)
                �
    GitHub Actions (CI/CD Pipeline)
                �
    Retrain � Validate � Deploy (ECS/Cloud Run)
```

### Testing Philosophy

**Phase-aligned testing approach:**
- **Data Integrity**: Schema validation, null checks across baseline/production splits
- **Model Unit Tests**: Input/output shape validation, corner case handling
- **API Integration Tests**: 100+ request load tests, latency verification (<50ms target)
- **Drift Simulation**: Inject altered distributions, assert detection triggers
- **CI Idempotency**: Multiple pipeline runs produce consistent results
- **Validation Gates**: Bad models blocked from deployment
- **Zero-Downtime Tests**: Continuous API availability during rolling updates

### Important Implementation Notes

**Feature Store Mock:**
- PostgreSQL stores feature transformation metadata (catalog)
- Redis caches online features for low-latency retrieval
- Transformation logic must be consistent across baseline and production data

**MLflow Integration:**
- All training runs log: parameters, metrics, model artifacts
- Model Registry tracks versions with stage transitions
- Inference service loads models via `mlflow.pyfunc.load_model(model_uri)`

**Drift Detection Configuration:**
- Statistical tests: Kolmogorov-Smirnov, Wasserstein Distance, Jensen-Shannon Divergence
- Threshold tuning required to balance false positives vs. detection sensitivity
- Baseline data should represent "healthy" production state

**CI/CD Trigger Mechanism:**
- Monitoring service calls GitHub Actions workflow dispatch API
- Payload includes: drift metrics, affected features, timestamp
- Workflow uses DVC to ensure data reproducibility

**Zero-Downtime Deployment:**
- Use cloud-native rolling updates (ECS task definitions, Cloud Run revisions)
- Health checks ensure new containers ready before old ones terminate
- Load balancer gradual traffic shift

## Project Phase Status

Refer to ProjectPlan.md for detailed phase breakdown. The project progresses through:
1. Foundation & Data Governance (DVC, Docker setup)
2. Baseline Model Training (MLflow integration)
3. Production Serving & Logging (FastAPI)
4. Continuous Monitoring (Evidently AI)
5. Automated CI/CD (GitHub Actions)
6. Frontend Dashboard (Next.js)

Each phase has specific testing requirements that must pass before moving forward.

## Additional Instructions
1. You are to think of yourself as a junior to mid-level software engineer and data scientist
2. Do not overuse the use of comments, create a comment outside of a function and comment sections of the code that you think may be hard to understand
3. Do not create addtional markdown files unless explicitly asked to. When asked to create one, drop it in the docs/ folder.
4. Do not use emoji anywhere, it is not required

##Frontend Aesthetics
You tend to converge toward generic, "on distribution" outputs. In frontend design, this creates what users call the "AI slop" aesthetic. Avoid this: make creative, distinctive frontends that surprise and delight. Focus on:

Typography: Choose fonts that are beautiful, unique, and interesting. Avoid generic fonts like Arial and Inter; opt instead for distinctive choices that elevate the frontend's aesthetics.

Color & Theme: Commit to a cohesive aesthetic. Use CSS variables for consistency. Dominant colors with sharp accents outperform timid, evenly-distributed palettes. Draw from IDE themes and cultural aesthetics for inspiration.

Motion: Use animations for effects and micro-interactions. Prioritize CSS-only solutions for HTML. Use Motion library for React when available. Focus on high-impact moments: one well-orchestrated page load with staggered reveals (animation-delay) creates more delight than scattered micro-interactions.

Backgrounds: Create atmosphere and depth rather than defaulting to solid colors. Layer CSS gradients, use geometric patterns, or add contextual effects that match the overall aesthetic.

Avoid generic AI-generated aesthetics:
- Overused font families (Inter, Roboto, Arial, system fonts)
- Clichéd color schemes (particularly purple gradients on white backgrounds)
- Predictable layouts and component patterns
- Cookie-cutter design that lacks context-specific character

Interpret creatively and make unexpected choices that feel genuinely designed for the context. Vary between light and dark themes, different fonts, different aesthetics. You still tend to converge on common choices (Space Grotesk, for example) across generations. Avoid this: it is critical that you think outside the box!
