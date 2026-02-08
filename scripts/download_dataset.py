import argparse
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


def download_uci_air_quality(output_dir: str = "data/baseline"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    zip_path = output_path / "AirQualityUCI.zip"
    csv_path = output_path / "AirQualityUCI.csv"

    if csv_path.exists():
        print(f"Dataset already exists at {csv_path}")
        return str(csv_path)

    url = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
    print(f"Downloading from {url}...")
    urlretrieve(url, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(output_path)

    zip_path.unlink()
    print(f"Dataset saved to {csv_path}")
    return str(csv_path)


def main():
    parser = argparse.ArgumentParser(description="Download UCI Air Quality dataset")
    parser.add_argument("--output-dir", type=str, default="data/baseline")
    args = parser.parse_args()
    download_uci_air_quality(args.output_dir)


if __name__ == "__main__":
    main()
