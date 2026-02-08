# Drift Guard

MLOps Reliability Engine -- a self-healing ML system that detects data/concept drift in production and triggers automated retraining, validation, and redeployment.

## Prerequisites

- Python 3.10+
- Node.js 18+
- uv (Python package manager)
- MLflow

## Backend Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements-dev.txt
cp .env.example .env
```

### Start MLflow

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlflow-artifacts \
  --host 0.0.0.0 --port 5000
```

### Start the API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

The API creates a local SQLite database (`data/driftguard.db`) on startup automatically. It starts without a model if none is registered -- train and register a model to MLflow to enable the `/predict` endpoint.

### Run Tests

```bash
pytest tests/ -v
```

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Runs on http://localhost:3000. Expects the API at http://localhost:8000 (configurable via `API_BASE_URL` env var).

## Development

```bash
ruff format .
ruff check --fix .
```

## Project Structure

```
driftguard/
  src/
    api/             # FastAPI inference service
    models/          # Training and inference logic
    monitoring/      # Drift detection (Evidently AI)
    feature_store/   # Feature transformation and storage
  frontend/          # Next.js dashboard
  scripts/           # Utility scripts
  tests/             # Test suites
  config/            # Configuration files
  data/              # DVC-tracked data
  .github/workflows/ # CI/CD pipelines
```

## Architecture

See [CLAUDE.md](CLAUDE.md) for detailed architecture and [ProjectPlan.md](ProjectPlan.md) for development phases.

## License

MIT
