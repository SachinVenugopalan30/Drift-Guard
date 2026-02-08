from src.feature_store.catalog import FeatureCatalog


def register_all_features():
    catalog = FeatureCatalog()

    feature_definitions = {
        "numeric": [
            ("CO(GT)", "Raw: Carbon monoxide ground truth (mg/m3)"),
            ("PT08.S1(CO)", "Raw: Tin oxide sensor response for CO"),
            ("NMHC(GT)", "Raw: Non-methanic hydrocarbons (ug/m3)"),
            ("PT08.S2(NMHC)", "Raw: Titania sensor response for NMHC"),
            ("NOx(GT)", "Raw: Nitrogen oxides (ppb)"),
            ("PT08.S3(NOx)", "Raw: Tungsten oxide sensor response for NOx"),
            ("NO2(GT)", "Raw: Nitrogen dioxide (ug/m3)"),
            ("PT08.S4(NO2)", "Raw: Tungsten oxide sensor response for NO2"),
            ("PT08.S5(O3)", "Raw: Indium oxide sensor response for O3"),
            ("T", "Raw: Temperature (Celsius)"),
            ("RH", "Raw: Relative humidity (%)"),
            ("AH", "Raw: Absolute humidity"),
            ("hour", "Extracted: Hour from datetime (0-23)"),
            ("day_of_week", "Extracted: Day of week from datetime (0=Monday)"),
            ("day_of_month", "Extracted: Day of month from datetime (1-31)"),
            ("month", "Extracted: Month from datetime (1-12)"),
            ("CO(GT)_lag_1", "Lag: CO reading 1 hour ago"),
            ("CO(GT)_lag_3", "Lag: CO reading 3 hours ago"),
            ("CO(GT)_lag_6", "Lag: CO reading 6 hours ago"),
            ("CO(GT)_roll_mean_6", "Rolling: CO 6-hour mean"),
            ("CO(GT)_roll_mean_24", "Rolling: CO 24-hour mean"),
            ("CO(GT)_roc", "Rate of change: CO difference from previous hour"),
        ],
        "binary": [
            ("is_weekend", "Computed: 1 if day_of_week >= 5, else 0"),
            ("is_night", "Computed: 1 if hour in [22-23, 0-5], else 0"),
        ],
    }

    print("Registering features to catalog...")
    catalog.register_feature_set(feature_definitions)

    print("\nFeature catalog contents:")
    for feature_type in ["numeric", "binary"]:
        features = catalog.list_features(feature_type)
        print(f"\n{feature_type.upper()} ({len(features)} features):")
        for feature in features:
            print(f"  - {feature['feature_name']}: {feature['transformation_logic']}")


if __name__ == "__main__":
    register_all_features()
