from datetime import datetime

import pandas as pd
from scipy import stats


class SimpleDriftDetector:
    """
    Simple drift detector using scipy statistical tests.
    More reliable than depending on Evidently's changing API.
    """

    def __init__(
        self,
        baseline_data: pd.DataFrame,
        drift_threshold: float = 0.5,
        pvalue_threshold: float = 0.05,
    ):
        """
        Initialize drift detector.

        Args:
            baseline_data: Reference data (baseline distribution)
            drift_threshold: Threshold for drift detection (share of drifted features)
            pvalue_threshold: P-value threshold for statistical significance
        """
        self.baseline_data = baseline_data
        self.drift_threshold = drift_threshold
        self.pvalue_threshold = pvalue_threshold

        print(f"SimpleDriftDetector initialized with {len(baseline_data):,} baseline samples")
        print(f"Drift threshold: {drift_threshold}")
        print(f"P-value threshold: {pvalue_threshold}")

    def detect_drift(
        self, production_data: pd.DataFrame, feature_columns: list[str] | None = None
    ) -> dict:
        """
        Detect drift between baseline and production data using KS test.

        Args:
            production_data: Current production data
            feature_columns: List of feature columns to check

        Returns:
            Dict with drift detection results
        """
        if len(production_data) == 0:
            return {"drift_detected": False, "message": "No production data to analyze"}

        print(f"\nAnalyzing drift on {len(production_data):,} production samples...")

        if feature_columns is None:
            feature_columns = self._get_numeric_columns(self.baseline_data)

        drifted_features = []

        for feature in feature_columns:
            if feature not in production_data.columns:
                continue

            baseline_values = self.baseline_data[feature].dropna()
            production_values = production_data[feature].dropna()

            if len(baseline_values) < 10 or len(production_values) < 10:
                continue

            ks_stat, p_value = stats.ks_2samp(baseline_values, production_values)

            is_drifted = p_value < self.pvalue_threshold

            if is_drifted:
                drifted_features.append(
                    {
                        "feature_name": feature,
                        "drift_score": float(ks_stat),
                        "p_value": float(p_value),
                        "stattest_name": "ks",
                        "threshold": self.pvalue_threshold,
                        "baseline_mean": float(baseline_values.mean()),
                        "production_mean": float(production_values.mean()),
                        "baseline_std": float(baseline_values.std()),
                        "production_std": float(production_values.std()),
                    }
                )

        drift_share = len(drifted_features) / len(feature_columns) if feature_columns else 0
        drift_detected = drift_share >= self.drift_threshold

        results = {
            "drift_detected": drift_detected,
            "drift_share": drift_share,
            "number_of_drifted_columns": len(drifted_features),
            "total_columns": len(feature_columns),
            "drifted_features": drifted_features,
            "timestamp": datetime.utcnow().isoformat(),
            "stattest": "ks",
        }

        if drift_detected:
            print("\n⚠️  DRIFT DETECTED!")
            print(f"   Share of drifted features: {drift_share:.2%}")
            print(f"   Number of drifted features: {len(drifted_features)}/{len(feature_columns)}")
            print("   Drifted features:")
            for feature in drifted_features:
                print(
                    f"     - {feature['feature_name']}: "
                    f"KS={feature['drift_score']:.4f}, "
                    f"p={feature['p_value']:.4e}, "
                    f"mean Δ={feature['production_mean'] - feature['baseline_mean']:.2f}"
                )
        else:
            print("\n✓ No significant drift detected")
            print(f"  Drift share: {drift_share:.2%} (threshold: {self.drift_threshold:.2%})")
            if len(drifted_features) > 0:
                print(f"  {len(drifted_features)} features show drift but below threshold")

        return results

    def _get_numeric_columns(self, df: pd.DataFrame) -> list[str]:
        """Get list of numeric columns from dataframe"""
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        exclude_cols = ["log_id", "prediction", "model_version"]
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

        return numeric_cols
