import argparse
from datetime import datetime

import pandas as pd

from src.config import settings
from src.models.feature_engineering import create_feature_pipeline
from src.monitoring.alert_manager import DriftAlertManager
from src.monitoring.cicd_trigger import CICDTrigger
from src.monitoring.data_extractor import ProductionDataExtractor
from src.monitoring.drift_detector_simple import SimpleDriftDetector


def monitor_and_trigger_pipeline(
    baseline_path: str,
    hours_back: int = 24,
    drift_threshold: float = None,
    auto_trigger: bool = True,
    use_github: bool = False,
):
    """
    Complete monitoring workflow: detect drift → create alerts → trigger CI/CD.

    Args:
        baseline_path: Path to baseline data
        hours_back: Hours of production data to analyze
        drift_threshold: Drift threshold (uses config if None)
        auto_trigger: Automatically trigger retraining if drift detected
        use_github: Use GitHub Actions (vs local pipeline)
    """
    print("=" * 80)
    print("DRIFT MONITORING & AUTO-RETRAINING")
    print("=" * 80)
    print(f"Timestamp: {datetime.utcnow().isoformat()}")
    print(f"Auto-trigger: {auto_trigger}")
    print(f"Platform: {'GitHub Actions' if use_github else 'Local Pipeline'}")

    # Step 1: Load baseline data
    print(f"\nLoading baseline data from {baseline_path}...")
    baseline_df = pd.read_parquet(baseline_path)
    feature_pipeline = create_feature_pipeline()
    baseline_df = feature_pipeline.fit_transform(baseline_df)
    print(f"Baseline samples: {len(baseline_df):,}")

    # Step 2: Extract production data
    print(f"\nExtracting production data (last {hours_back} hours)...")
    extractor = ProductionDataExtractor()
    production_df = extractor.extract_recent_data(hours=hours_back, min_samples=10)

    if len(production_df) == 0:
        print("\n⚠️  No production data found. Exiting.")
        return None

    print(f"Production samples: {len(production_df):,}")

    # Step 3: Detect drift
    print(f"\n{'=' * 80}")
    print("DRIFT DETECTION")
    print(f"{'=' * 80}")

    drift_threshold = drift_threshold or settings.drift_threshold_ks_test
    detector = SimpleDriftDetector(baseline_data=baseline_df, drift_threshold=drift_threshold)

    feature_columns = [
        "CO(GT)",
        "PT08.S1(CO)",
        "NOx(GT)",
        "PT08.S3(NOx)",
        "NO2(GT)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "T",
        "RH",
        "AH",
    ]

    drift_results = detector.detect_drift(
        production_data=production_df, feature_columns=feature_columns
    )

    # Step 4: Create alerts if drift detected
    if drift_results.get("drift_detected", False):
        print(f"\n{'=' * 80}")
        print("CREATING DRIFT ALERTS")
        print(f"{'=' * 80}")

        alert_manager = DriftAlertManager()
        alert_ids = alert_manager.create_alert(drift_results, status="active")

        if alert_ids:
            print(f"Created {len(alert_ids)} drift alerts")

    # Step 5: Trigger retraining if configured
    if auto_trigger:
        print(f"\n{'=' * 80}")
        print("EVALUATING RETRAINING TRIGGER")
        print(f"{'=' * 80}")

        trigger = CICDTrigger()

        if trigger.should_trigger_retraining(drift_results):
            print("✓ Drift threshold exceeded - triggering retraining")

            if use_github:
                success = trigger.trigger_github_actions(drift_results)
            else:
                success = trigger.trigger_local_pipeline(drift_results, current_model_rmse=3.5)

            if success:
                print("\n✓ Retraining pipeline triggered successfully")
            else:
                print("\n✗ Failed to trigger retraining pipeline")

            return success
        else:
            print("✓ Drift detected but below retraining threshold")
            print("  No action taken")
            return False
    else:
        print("\n⚠️  Auto-trigger disabled - manual intervention required")
        return None

    print(f"\n{'=' * 80}")
    print("MONITORING COMPLETE")
    print(f"{'=' * 80}")


def main():
    parser = argparse.ArgumentParser(description="Monitor drift and trigger retraining")
    parser.add_argument(
        "--baseline",
        type=str,
        default="data/baseline/processed_baseline.parquet",
        help="Path to baseline data",
    )
    parser.add_argument("--hours", type=int, default=24, help="Hours of production data")
    parser.add_argument("--threshold", type=float, default=None, help="Drift threshold")
    parser.add_argument("--no-trigger", action="store_true", help="Disable auto-trigger")
    parser.add_argument("--github", action="store_true", help="Use GitHub Actions (vs local)")

    args = parser.parse_args()

    monitor_and_trigger_pipeline(
        baseline_path=args.baseline,
        hours_back=args.hours,
        drift_threshold=args.threshold,
        auto_trigger=not args.no_trigger,
        use_github=args.github,
    )


if __name__ == "__main__":
    main()
