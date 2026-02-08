import subprocess

import requests

from src.config import settings


class CICDTrigger:
    """
    Triggers CI/CD pipeline when drift is detected.
    Can trigger GitHub Actions workflow or local pipeline.
    """

    def __init__(self, github_token: str | None = None):
        self.github_token = github_token or settings.github_token
        self.github_repo = settings.github_repo
        self.workflow_id = settings.github_workflow_id

    def trigger_github_actions(self, drift_results: dict) -> bool:
        """
        Trigger GitHub Actions workflow via repository_dispatch event.

        Args:
            drift_results: Drift detection results

        Returns:
            True if successful, False otherwise
        """
        if not self.github_token or not self.github_repo:
            print("⚠️  GitHub credentials not configured")
            return False

        url = f"https://api.github.com/repos/{self.github_repo}/dispatches"

        headers = {
            "Accept": "application/vnd.github.v3+json",
            "Authorization": f"token {self.github_token}",
        }

        payload = {
            "event_type": "drift_detected",
            "client_payload": {
                "drift_share": drift_results.get("drift_share"),
                "drifted_features": drift_results.get("drifted_features"),
                "timestamp": drift_results.get("timestamp"),
            },
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()

            print("✓ GitHub Actions workflow triggered successfully")
            return True

        except requests.exceptions.RequestException as e:
            print(f"✗ Failed to trigger GitHub Actions: {e}")
            return False

    def trigger_local_pipeline(self, drift_results: dict, current_model_rmse: float = 3.5) -> bool:
        """
        Trigger local CI/CD pipeline (for testing/development).

        Args:
            drift_results: Drift detection results
            current_model_rmse: Current production model RMSE

        Returns:
            True if successful, False otherwise
        """
        print("\n" + "=" * 80)
        print("TRIGGERING LOCAL CI/CD PIPELINE")
        print("=" * 80)
        print(f"Drift detected: {drift_results.get('drift_detected')}")
        print(f"Drift share: {drift_results.get('drift_share', 0):.2%}")
        print(f"Drifted features: {drift_results.get('number_of_drifted_columns', 0)}")

        try:
            result = subprocess.run(
                [
                    "python",
                    "scripts/test_cicd_pipeline.py",
                    "--current-rmse",
                    str(current_model_rmse),
                    "--threshold",
                    "3.0",
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )

            if result.returncode == 0:
                print("\n✓ Pipeline completed successfully")
                print(result.stdout)
                return True
            else:
                print("\n✗ Pipeline failed")
                print(result.stderr)
                return False

        except subprocess.TimeoutExpired:
            print("✗ Pipeline timed out")
            return False
        except Exception as e:
            print(f"✗ Error triggering pipeline: {e}")
            return False

    def should_trigger_retraining(self, drift_results: dict) -> bool:
        """
        Determine if retraining should be triggered based on drift results.

        Args:
            drift_results: Drift detection results

        Returns:
            True if retraining should be triggered
        """
        if not drift_results.get("drift_detected", False):
            return False

        drift_share = drift_results.get("drift_share", 0)
        drifted_count = drift_results.get("number_of_drifted_columns", 0)

        # Trigger if drift share exceeds threshold or critical features are drifted
        if drift_share >= 0.3:  # 30% of features drifted
            return True

        # Check if critical features are drifted
        critical_features = ["CO(GT)", "NOx(GT)", "T"]
        drifted_feature_names = [
            f["feature_name"] for f in drift_results.get("drifted_features", [])
        ]

        if any(feature in drifted_feature_names for feature in critical_features):
            return True

        return False
