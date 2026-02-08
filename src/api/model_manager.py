import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

from src.config import settings


class ModelManager:
    """
    Manages model loading from MLflow Model Registry.
    Loads the latest production model on startup.
    """

    def __init__(self):
        self.client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        self.model = None
        self.model_version = None
        self.model_uri = None

    async def load_model(self, stage: str = None):
        """
        Load model from MLflow Model Registry.

        Args:
            stage: Model stage to load (Production, Staging, etc.)
                   If None, loads the latest version regardless of stage
        """
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        model_name = settings.model_registry_name

        try:
            if stage:
                versions = self.client.get_latest_versions(model_name, stages=[stage])
                if not versions:
                    print(f"No model found in stage '{stage}', loading latest version")
                    versions = self.client.search_model_versions(f"name='{model_name}'")
                    if not versions:
                        raise ValueError(f"No model versions found for {model_name}")
                    latest_version = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]
                else:
                    latest_version = versions[0]
            else:
                versions = self.client.search_model_versions(f"name='{model_name}'")
                if not versions:
                    raise ValueError(f"No model versions found for {model_name}")
                latest_version = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]

            self.model_version = latest_version.version
            self.model_uri = f"models:/{model_name}/{self.model_version}"

            print(f"Loading model: {self.model_uri}")
            self.model = mlflow.pyfunc.load_model(self.model_uri)

            print(f"Model loaded successfully: version {self.model_version}")

        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print(
                "API will start without a model. Train and register a model to enable predictions."
            )

    def predict(self, features):
        """
        Make predictions using the loaded model.

        Args:
            features: Input features (DataFrame or dict)

        Returns:
            Predictions array
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        return self.model.predict(features)

    def get_model_info(self) -> dict:
        """Get information about the currently loaded model"""
        return {
            "model_name": settings.model_registry_name,
            "model_version": self.model_version,
            "model_uri": self.model_uri,
        }
