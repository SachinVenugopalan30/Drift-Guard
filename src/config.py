from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    sqlite_db_path: str = "data/driftguard.db"

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_artifact_root: str = "./mlflow-artifacts"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4

    drift_check_interval_seconds: int = 3600
    drift_threshold_ks_test: float = 0.05
    drift_threshold_wasserstein: float = 0.1
    drift_threshold_js_divergence: float = 0.1

    model_registry_name: str = "driftguard-model"
    model_stage: str = "Production"

    github_token: str = ""
    github_repo: str = ""
    github_workflow_id: str = "retrain-deploy.yml"

    environment: str = "development"
    log_level: str = "INFO"

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


settings = Settings()
