from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.model_manager import ModelManager
from src.api.routes import deployments, drift, prediction
from src.config import settings
from src.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Loads the model on startup and cleans up on shutdown.
    """
    print("Starting up DriftGuard API...")
    print(f"Environment: {settings.environment}")
    print(f"MLflow Tracking URI: {settings.mlflow_tracking_uri}")

    init_db()

    model_manager = ModelManager()
    await model_manager.load_model()
    app.state.model_manager = model_manager

    if model_manager.model is not None:
        print(f"Model loaded: {model_manager.model_version}")
    else:
        print(
            "No model loaded - prediction endpoint will be unavailable until a model is registered"
        )
    print("API ready to serve requests")

    yield

    print("Shutting down DriftGuard API...")


app = FastAPI(
    title="DriftGuard Inference API",
    description="Production ML inference service with automated drift detection",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction.router, prefix="/api/v1", tags=["predictions"])
app.include_router(drift.router, prefix="/api/v1", tags=["drift"])
app.include_router(deployments.router, prefix="/api/v1", tags=["deployments"])


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "environment": settings.environment,
        "model_registry": settings.model_registry_name,
    }


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "service": "DriftGuard Inference API",
        "version": "0.1.0",
        "documentation": "/docs",
        "health": "/health",
    }
