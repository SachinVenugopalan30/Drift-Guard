import pandas as pd
import pytest

from src.models.data_loader import AirQualityDataLoader

HEADER = "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;"

ROWS = [
    "10/03/2004;18.00.00;2,6;1360;150;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;",
    "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;",
    "10/03/2004;20.00.00;2,2;1402;88;9,0;939;131;1140;114;1555;1074;11,9;54,0;0,7502;;",
    "10/03/2004;21.00.00;2,2;1376;80;9,2;948;172;1092;122;1584;1203;11,0;60,0;0,7867;;",
    "10/03/2004;22.00.00;1,6;1272;51;6,5;836;131;1205;116;1490;1110;11,2;59,6;0,7888;;",
]


def _write_csv(tmp_path, filename, rows):
    content = HEADER + "\n" + "\n".join(rows) + "\n"
    csv_file = tmp_path / filename
    csv_file.write_text(content)
    return str(csv_file)


@pytest.fixture
def sample_csv(tmp_path):
    return _write_csv(tmp_path, "AirQualityUCI.csv", ROWS)


def test_load_csv(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert len(df) == 5
    assert "datetime" in df.columns
    assert "C6H6(GT)" in df.columns


def test_european_decimal_parsing(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert df["CO(GT)"].iloc[0] == pytest.approx(2.6)
    assert df["T"].iloc[0] == pytest.approx(13.6)


def test_missing_values_handled(tmp_path):
    rows = [
        "10/03/2004;18.00.00;-200;1360;-200;11,9;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;",
        "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;",
    ]
    csv_path = _write_csv(tmp_path, "missing.csv", rows)
    loader = AirQualityDataLoader(csv_path)
    df = loader.load()
    assert df["CO(GT)"].isna().sum() == 1
    assert df["NMHC(GT)"].isna().sum() == 1


def test_datetime_column_created(sample_csv):
    loader = AirQualityDataLoader(sample_csv)
    df = loader.load()
    assert pd.api.types.is_datetime64_any_dtype(df["datetime"])


def test_validate_removes_rows_with_missing_target(tmp_path):
    rows = [
        "10/03/2004;18.00.00;2,6;1360;150;-200;1046;166;1056;113;1692;1268;13,6;48,9;0,7578;;",
        "10/03/2004;19.00.00;2;1292;112;9,4;955;103;1174;92;1559;972;13,3;47,7;0,7255;;",
    ]
    csv_path = _write_csv(tmp_path, "bad_target.csv", rows)
    loader = AirQualityDataLoader(csv_path)
    df = loader.load()
    df = loader.validate(df)
    assert len(df) == 1
