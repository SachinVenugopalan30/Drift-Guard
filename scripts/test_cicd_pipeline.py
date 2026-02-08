import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.config import settings


class CICDPipelineSimulator:
    """
    Simulates the CI/CD pipeline for local testing.
    Mimics GitHub Actions workflow: retrain → validate → deploy
    """

    def __init__(self, improvement_threshold: float = 5.0):
        self.improvement_threshold = improvement_threshold
        self.mlflow_client = MlflowClient(settings.mlflow_tracking_uri)

    def step_pull_data(self):
        """Step 1: Pull data with DVC"""
        print("\n" + "=" * 80)
        print("STEP 1: PULL DATA (DVC)")
        print("=" * 80)

        # In production, this would run: dvc pull
        # For now, we already have the data locally
        print("✓ Data available locally (DVC pull skipped)")
        return True

    def step_retrain_model(self):
        """Step 2: Retrain model"""
        print("\n" + "=" * 80)
        print("STEP 2: RETRAIN MODEL")
        print("=" * 80)

        try:
            # Run training script
            result = subprocess.run(
                [
                    sys.executable,
                    "src/models/train.py",
                    "--config",
                    "config/baseline.yaml",
                ],
                env={**subprocess.os.environ, "PYTHONPATH": str(Path.cwd())},
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                print(f"✗ Training failed:\n{result.stderr}")
                return None

            print("✓ Training completed successfully")

            # Get latest model version
            versions = self.mlflow_client.search_model_versions(
                f"name='{settings.model_registry_name}'"
            )
            latest_version = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]

            # Get metrics from latest run
            run = self.mlflow_client.get_run(latest_version.run_id)
            metrics = run.data.metrics

            training_results = {
                "model_version": latest_version.version,
                "run_id": latest_version.run_id,
                "val_rmse": metrics.get("val_rmse", 0),
                "val_mae": metrics.get("val_mae", 0),
                "val_r2": metrics.get("val_r2_score", 0),
            }

            print(f"  Model version: {training_results['model_version']}")
            print(f"  Run ID: {training_results['run_id']}")
            print(f"  Validation RMSE: ${training_results['val_rmse']:.2f}")
            print(f"  Validation R²: {training_results['val_r2']:.4f}")

            return training_results

        except Exception as e:
            print(f"✗ Error during training: {e}")
            return None

    def step_validate_model(self, training_results: dict, current_rmse: float):
        """Step 3: Validate model performance"""
        print("\n" + "=" * 80)
        print("STEP 3: VALIDATE MODEL")
        print("=" * 80)

        new_rmse = training_results["val_rmse"]
        improvement_pct = ((current_rmse - new_rmse) / current_rmse) * 100

        print(f"Current model RMSE: ${current_rmse:.2f}")
        print(f"New model RMSE: ${new_rmse:.2f}")
        print(f"Improvement: {improvement_pct:.2f}%")
        print(f"Threshold: {self.improvement_threshold}%")

        validation_passed = improvement_pct >= self.improvement_threshold

        if validation_passed:
            print("\n✓ VALIDATION PASSED")
            print(
                f"  Model improved by {improvement_pct:.2f}% (required: {self.improvement_threshold}%)"
            )
        else:
            print("\n✗ VALIDATION FAILED")
            print(
                f"  Model improved by {improvement_pct:.2f}% (required: {self.improvement_threshold}%)"
            )
            print("  Deployment blocked")

        return {
            "passed": validation_passed,
            "improvement_pct": improvement_pct,
            "current_rmse": current_rmse,
            "new_rmse": new_rmse,
        }

    def step_deploy_model(self, training_results: dict):
        """Step 4: Deploy model (simulation)"""
        print("\n" + "=" * 80)
        print("STEP 4: DEPLOY MODEL")
        print("=" * 80)

        model_version = training_results["model_version"]

        print(f"Deploying model version {model_version}...")

        # In production, this would:
        # 1. Build Docker image: docker build -t driftguard-api:v{model_version}
        # 2. Push to registry: docker push driftguard-api:v{model_version}
        # 3. Update ECS/Cloud Run with new image
        # 4. Perform rolling deployment with health checks

        print("\n  Deployment steps (simulated):")
        print(f"    1. Build Docker image: driftguard-api:v{model_version}")
        print("    2. Push to container registry")
        print("    3. Update service configuration")
        print("    4. Trigger rolling deployment")
        print("    5. Health check validation")

        try:
            import json

            from src.db import get_connection

            conn = get_connection()
            conn.execute(
                """
                INSERT INTO model_deployments
                    (model_version, mlflow_run_id, git_commit_hash, deployment_status, metrics)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(model_version),
                    training_results["run_id"],
                    "local_test",
                    "active",
                    json.dumps(
                        {
                            "val_rmse": training_results["val_rmse"],
                            "val_r2": training_results["val_r2"],
                        }
                    ),
                ),
            )
            conn.commit()
            conn.close()

            print("\nDeployment record created in database")

        except Exception as e:
            print(f"\nCould not record deployment: {e}")

        print("\n✓ DEPLOYMENT COMPLETE")
        return True

    def run_pipeline(self, current_model_rmse: float = 3.5, force_deploy: bool = False):
        """Run the complete CI/CD pipeline"""
        print("\n" + "=" * 80)
        print("CI/CD PIPELINE SIMULATION")
        print("=" * 80)
        print(f"Timestamp: {datetime.now().isoformat()}")
        print(f"Improvement threshold: {self.improvement_threshold}%")
        print(f"Force deploy: {force_deploy}")

        # Step 1: Pull data
        if not self.step_pull_data():
            return False

        # Step 2: Retrain model
        training_results = self.step_retrain_model()
        if not training_results:
            return False

        # Step 3: Validate model
        validation_results = self.step_validate_model(training_results, current_model_rmse)

        # Step 4: Deploy if validation passed or forced
        if validation_results["passed"] or force_deploy:
            self.step_deploy_model(training_results)
            pipeline_status = "SUCCESS"
        else:
            print("\n✗ Deployment skipped due to validation failure")
            pipeline_status = "VALIDATION_FAILED"

        # Summary
        print("\n" + "=" * 80)
        print(f"PIPELINE COMPLETE: {pipeline_status}")
        print("=" * 80)
        print(f"Model version: {training_results['model_version']}")
        print(f"RMSE improvement: {validation_results['improvement_pct']:.2f}%")
        print(f"Deployed: {validation_results['passed'] or force_deploy}")

        return validation_results["passed"] or force_deploy


def main():
    parser = argparse.ArgumentParser(description="Test CI/CD pipeline locally")
    parser.add_argument(
        "--current-rmse",
        type=float,
        default=3.5,
        help="Current production model RMSE (for comparison)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="Minimum improvement percentage required",
    )
    parser.add_argument(
        "--force-deploy", action="store_true", help="Deploy even if validation fails"
    )

    args = parser.parse_args()

    pipeline = CICDPipelineSimulator(improvement_threshold=args.threshold)
    success = pipeline.run_pipeline(
        current_model_rmse=args.current_rmse, force_deploy=args.force_deploy
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
