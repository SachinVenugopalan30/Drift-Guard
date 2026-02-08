from datetime import datetime
from pathlib import Path

import pandas as pd
from evidently.metrics import DataDriftTable
from evidently.report import Report


class DriftDetector:
    """
    Detects data drift using Evidently AI.
    Compares production data distributions against baseline reference data.
    """

    def __init__(
        self,
        baseline_data: pd.DataFrame,
        drift_threshold: float = 0.5,
        stattest: str = "ks",
    ):
        """
        Initialize drift detector.

        Args:
            baseline_data: Reference data (baseline distribution)
            drift_threshold: Threshold for drift detection (0-1, share of drifted features)
            stattest: Statistical test to use ('ks', 'wasserstein', 'jensenshannon', 'psi')
        """
        self.baseline_data = baseline_data
        self.drift_threshold = drift_threshold
        self.stattest = stattest

        print(f"DriftDetector initialized with {len(baseline_data):,} baseline samples")
        print(f"Drift threshold: {drift_threshold}")
        print(f"Statistical test: {stattest}")

    def detect_drift(
        self, production_data: pd.DataFrame, feature_columns: list[str] | None = None
    ) -> dict:
        """
        Detect drift between baseline and production data.

        Args:
            production_data: Current production data
            feature_columns: List of feature columns to check (if None, use all numeric)

        Returns:
            Dict with drift detection results
        """
        if len(production_data) == 0:
            return {"drift_detected": False, "message": "No production data to analyze"}

        print(f"\nAnalyzing drift on {len(production_data):,} production samples...")

        if feature_columns is None:
            feature_columns = self._get_numeric_columns(self.baseline_data)

        baseline_subset = self.baseline_data[feature_columns].copy()
        production_subset = production_data[feature_columns].copy()

        data_drift_report = Report(metrics=[DataDriftTable()])

        data_drift_report.run(
            reference_data=baseline_subset, current_data=production_subset, column_mapping=None
        )

        report_dict = data_drift_report.as_dict()

        drift_results = self._parse_drift_report(report_dict, feature_columns)

        return drift_results

    def _parse_drift_report(self, report_dict: dict, feature_columns: list[str]) -> dict:
        """Parse Evidently report and extract drift metrics"""
        try:
            metrics = report_dict["metrics"][0]["result"]

            dataset_drift = metrics.get("dataset_drift", False)
            drift_share = metrics.get("share_of_drifted_columns", 0.0)
            number_of_drifted_columns = metrics.get("number_of_drifted_columns", 0)

            drift_by_columns = metrics.get("drift_by_columns", {})

            drifted_features = []
            for feature_name, drift_info in drift_by_columns.items():
                if drift_info.get("drift_detected", False):
                    drifted_features.append(
                        {
                            "feature_name": feature_name,
                            "drift_score": drift_info.get("drift_score", 0.0),
                            "stattest_name": drift_info.get("stattest_name", self.stattest),
                            "threshold": drift_info.get("stattest_threshold", 0.05),
                        }
                    )

            drift_detected = dataset_drift and drift_share >= self.drift_threshold

            results = {
                "drift_detected": drift_detected,
                "drift_share": drift_share,
                "number_of_drifted_columns": number_of_drifted_columns,
                "total_columns": len(feature_columns),
                "drifted_features": drifted_features,
                "timestamp": datetime.utcnow().isoformat(),
                "stattest": self.stattest,
            }

            if drift_detected:
                print("\n⚠️  DRIFT DETECTED!")
                print(f"   Share of drifted features: {drift_share:.2%}")
                print(
                    f"   Number of drifted features: {number_of_drifted_columns}/{len(feature_columns)}"
                )
                print("   Drifted features:")
                for feature in drifted_features:
                    print(f"     - {feature['feature_name']}: score={feature['drift_score']:.4f}")
            else:
                print("\n✓ No significant drift detected")
                print(f"  Drift share: {drift_share:.2%} (threshold: {self.drift_threshold:.2%})")

            return results

        except Exception as e:
            print(f"Error parsing drift report: {e}")
            return {
                "drift_detected": False,
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat(),
            }

    def _get_numeric_columns(self, df: pd.DataFrame) -> list[str]:
        """Get list of numeric columns from dataframe"""
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        exclude_cols = ["log_id", "prediction"]
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

        return numeric_cols

    def generate_html_report(
        self,
        production_data: pd.DataFrame,
        output_path: str = "reports/drift_report.html",
        feature_columns: list[str] | None = None,
    ):
        """
        Generate detailed HTML drift report.

        Args:
            production_data: Current production data
            output_path: Path to save HTML report
            feature_columns: Columns to analyze
        """
        if feature_columns is None:
            feature_columns = self._get_numeric_columns(self.baseline_data)

        baseline_subset = self.baseline_data[feature_columns].copy()
        production_subset = production_data[feature_columns].copy()

        data_drift_report = Report(metrics=[DataDriftTable()])

        data_drift_report.run(
            reference_data=baseline_subset, current_data=production_subset, column_mapping=None
        )

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        data_drift_report.save_html(str(output_file))

        print(f"\nHTML drift report saved to: {output_file}")

        return str(output_file)
