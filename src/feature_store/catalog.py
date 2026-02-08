from src.db import get_connection


class FeatureCatalog:
    """
    Manages feature definitions and metadata in SQLite.
    Stores transformation logic and feature types for reproducibility.
    """

    def register_feature(
        self,
        feature_name: str,
        feature_type: str,
        transformation_logic: str | None = None,
    ):
        conn = get_connection()
        conn.execute(
            """
            INSERT INTO feature_catalog (feature_name, feature_type, transformation_logic)
            VALUES (?, ?, ?)
            ON CONFLICT (feature_name)
            DO UPDATE SET
                feature_type = excluded.feature_type,
                transformation_logic = excluded.transformation_logic,
                updated_at = datetime('now')
            """,
            (feature_name, feature_type, transformation_logic),
        )
        conn.commit()
        conn.close()

    def register_feature_set(self, feature_definitions: dict):
        for feature_type, features in feature_definitions.items():
            for feature_info in features:
                if isinstance(feature_info, tuple):
                    feature_name, transformation_logic = feature_info
                else:
                    feature_name = feature_info
                    transformation_logic = None

                self.register_feature(feature_name, feature_type, transformation_logic)

        print(f"Registered {sum(len(v) for v in feature_definitions.values())} features to catalog")

    def get_feature(self, feature_name: str) -> dict | None:
        """Get feature definition by name"""
        conn = get_connection()
        cur = conn.execute(
            "SELECT * FROM feature_catalog WHERE feature_name = ?",
            (feature_name,),
        )
        row = cur.fetchone()
        conn.close()
        return dict(row) if row else None

    def list_features(self, feature_type: str | None = None) -> list[dict]:
        """List all features, optionally filtered by type"""
        conn = get_connection()
        if feature_type:
            cur = conn.execute(
                "SELECT * FROM feature_catalog WHERE feature_type = ? ORDER BY feature_name",
                (feature_type,),
            )
        else:
            cur = conn.execute("SELECT * FROM feature_catalog ORDER BY feature_type, feature_name")
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows

    def delete_feature(self, feature_name: str):
        """Remove a feature from the catalog"""
        conn = get_connection()
        conn.execute("DELETE FROM feature_catalog WHERE feature_name = ?", (feature_name,))
        conn.commit()
        conn.close()
