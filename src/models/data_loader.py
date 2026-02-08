from pathlib import Path

import pandas as pd

SENSOR_COLUMNS = [
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]

TARGET_COLUMN = "C6H6(GT)"


class AirQualityDataLoader:
    """
    Loads and cleans the UCI Air Quality dataset.
    Handles the European CSV format (semicolon-delimited, comma decimals)
    and replaces -200 sentinel values with NaN.
    """

    def __init__(self, file_path: str):
        self.file_path = Path(file_path)

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.file_path,
            sep=";",
            decimal=",",
            na_values=["", " "],
            low_memory=False,
        )

        # Drop unnamed trailing columns from the CSV format
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

        # Drop rows where Date is missing (empty trailing rows)
        df = df.dropna(subset=["Date"])

        df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S")
        df = df.drop(columns=["Date", "Time"])

        for col in SENSOR_COLUMNS:
            if col in df.columns:
                df[col] = df[col].replace(-200, pd.NA).astype("Float64")

        return df.sort_values("datetime").reset_index(drop=True)

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        initial_count = len(df)

        df = df.dropna(subset=[TARGET_COLUMN])

        for col in SENSOR_COLUMNS:
            if col in df.columns and col != TARGET_COLUMN:
                df = df[df[col].isna() | (df[col] >= 0)]

        removed = initial_count - len(df)
        if removed > 0:
            print(
                f"Validation removed {removed:,} invalid records "
                f"({removed / initial_count * 100:.2f}%)"
            )

        return df.reset_index(drop=True)
