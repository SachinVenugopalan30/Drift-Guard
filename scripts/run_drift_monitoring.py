import argparse
from datetime import datetime

import pandas as pd

from src.config import settings
from src.monitoring.alert_manager import DriftAlertManager
from src.monitoring.data_extractor import ProductionDataExtractor
from src.monitoring.drift_detector_simple import SimpleDriftDetector


def run_drift_monitoring(
    baseline_path: str,
    hours_back: int = 24,
    drift_threshold: float = None,
    stattest: str = "ks",
    generate_report: bool = True,
    create_alerts: bool = True,
):
    """
    Run drift monitoring workflow.

    Args:
        baseline_path: Path to baseline reference data
        hours_back: Hours of production data to analyze
        drift_threshold: Drift threshold (uses config default if None)
        stattest: Statistical test ('ks', 'wasserstein', 'jensenshannon')
        generate_report: Whether to generate HTML report
        create_alerts: Whether to create database alerts
    """
    print("=" * 80)
    print("DRIFT MONITORING SERVICE")
    print("=" * 80)
    print(f"Timestamp: {datetime.utcnow().isoformat()}")
    print(f"Environment: {settings.environment}")

    print(f"\nLoading baseline data from {baseline_path}...")
    baseline_df = pd.read_parquet(baseline_path)
    print(f"Baseline samples: {len(baseline_df):,}")
    print(f"Date range: {baseline_df['datetime'].min()} to {baseline_df['datetime'].max()}")

    from src.models.feature_engineering import create_feature_pipeline

    feature_pipeline = create_feature_pipeline()
    baseline_df = feature_pipeline.fit_transform(baseline_df)
    print("Applied feature engineering to baseline data")

    drift_threshold = drift_threshold or settings.drift_threshold_ks_test
    detector = SimpleDriftDetector(
        baseline_data=baseline_df, drift_threshold=drift_threshold, pvalue_threshold=0.05
    )

    print(f"\nExtracting production data (last {hours_back} hours)...")
    extractor = ProductionDataExtractor()

    stats = extractor.get_production_stats()
    print(f"Total production logs: {stats['total_logs']}")
    print(f"Log date range: {stats['earliest']} to {stats['latest']}")

    production_df = extractor.extract_recent_data(hours=hours_back, min_samples=10)

    if len(production_df) == 0:
        print("\n⚠️  No production data found. Skipping drift analysis.")
        return None

    print(f"Production samples: {len(production_df):,}")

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

    available_features = [col for col in feature_columns if col in production_df.columns]
    print(f"Monitoring {len(available_features)} features for drift")

    print(f"\n{'=' * 80}")
    print("RUNNING DRIFT DETECTION")
    print(f"{'=' * 80}")

    drift_results = detector.detect_drift(
        production_data=production_df, feature_columns=available_features
    )

    # Note: HTML report generation requires Evidently, skipping for now

    if create_alerts and drift_results.get("drift_detected", False):
        print(f"\n{'=' * 80}")
        print("CREATING DRIFT ALERTS")
        print(f"{'=' * 80}")

        alert_manager = DriftAlertManager()
        alert_ids = alert_manager.create_alert(drift_results, status="active")

        if alert_ids:
            print(f"Alert IDs: {alert_ids}")

            summary = alert_manager.get_alert_summary()
            print("\nAlert Summary:")
            print(f"  Active alerts: {summary['active_alerts']}")
            print(f"  Resolved alerts: {summary['resolved_alerts']}")
            print(f"  Affected features: {summary['affected_features']}")

    print(f"\n{'=' * 80}")
    print("MONITORING COMPLETE")
    print(f"{'=' * 80}")

    return drift_results


def main():
    parser = argparse.ArgumentParser(description="Run drift monitoring service")
    parser.add_argument(
        "--baseline",
        type=str,
        default="data/baseline/processed_baseline.parquet",
        help="Path to baseline data",
    )
    parser.add_argument("--hours", type=int, default=24, help="Hours of production data to analyze")
    parser.add_argument("--threshold", type=float, default=None, help="Drift threshold (0-1)")
    parser.add_argument(
        "--stattest",
        type=str,
        default="ks",
        choices=["ks", "wasserstein", "jensenshannon", "psi"],
        help="Statistical test",
    )
    parser.add_argument("--no-report", action="store_true", help="Skip HTML report generation")
    parser.add_argument("--no-alerts", action="store_true", help="Skip alert creation")

    args = parser.parse_args()

    run_drift_monitoring(
        baseline_path=args.baseline,
        hours_back=args.hours,
        drift_threshold=args.threshold,
        stattest=args.stattest,
        generate_report=not args.no_report,
        create_alerts=not args.no_alerts,
    )


if __name__ == "__main__":
    main()
