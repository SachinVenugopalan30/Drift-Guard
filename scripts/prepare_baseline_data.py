import argparse
from pathlib import Path

from src.models.data_loader import AirQualityDataLoader


def main():
    parser = argparse.ArgumentParser(
        description="Prepare baseline dataset from UCI Air Quality CSV"
    )
    parser.add_argument(
        "--input", type=str, default="data/baseline/AirQualityUCI.csv", help="Input CSV path"
    )
    parser.add_argument(
        "--output", type=str, default="data/baseline/processed_baseline.parquet", help="Output file"
    )
    parser.add_argument(
        "--sample-frac", type=float, default=None, help="Sample fraction for testing"
    )
    args = parser.parse_args()

    print("=" * 80)
    print("PREPARING BASELINE DATASET")
    print("=" * 80)

    loader = AirQualityDataLoader(args.input)
    print(f"\nLoading data from {args.input}")
    df = loader.load()
    print(f"Total records loaded: {len(df):,}")
    print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")

    print("\nValidating and cleaning data...")
    df = loader.validate(df)
    print(f"Records after validation: {len(df):,}")

    if args.sample_frac is not None and 0 < args.sample_frac < 1:
        df = df.sample(frac=args.sample_frac, random_state=42)
        print(f"Sampled to {len(df):,} records")

    print("\nDataset statistics:")
    print(df[["CO(GT)", "C6H6(GT)", "NOx(GT)", "T", "RH"]].describe())

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {output_path}...")
    df.to_parquet(output_path, engine="pyarrow", compression="snappy", index=False)
    print(f"Saved {len(df):,} records ({output_path.stat().st_size / 1024:.1f} KB)")

    print("\n" + "=" * 80)
    print("BASELINE DATASET PREPARATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
