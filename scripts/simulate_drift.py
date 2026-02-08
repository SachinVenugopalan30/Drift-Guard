import argparse
import time
from datetime import datetime, timedelta

import numpy as np
import requests

API_URL = "http://localhost:8000/api/v1/predict"


def generate_normal_readings(n: int = 50, seed: int = 42) -> list[dict]:
    """Generate normal air quality readings (similar to baseline)"""
    np.random.seed(seed)
    base_time = datetime.now() - timedelta(hours=n)

    readings = []
    for i in range(n):
        reading = {
            "datetime": (base_time + timedelta(hours=i)).isoformat(),
            "CO_GT": float(np.random.uniform(0.5, 5.0)),
            "PT08_S1_CO": float(np.random.uniform(600, 2000)),
            "NMHC_GT": float(np.random.uniform(10, 300)),
            "PT08_S2_NMHC": float(np.random.uniform(600, 1600)),
            "NOx_GT": float(np.random.uniform(50, 500)),
            "PT08_S3_NOx": float(np.random.uniform(300, 1500)),
            "NO2_GT": float(np.random.uniform(30, 250)),
            "PT08_S4_NO2": float(np.random.uniform(700, 2000)),
            "PT08_S5_O3": float(np.random.uniform(500, 2500)),
            "T": float(np.random.uniform(5, 35)),
            "RH": float(np.random.uniform(20, 80)),
            "AH": float(np.random.uniform(0.3, 1.5)),
        }
        readings.append(reading)

    return readings


def generate_drifted_readings(n: int = 50, drift_factor: float = 2.0, seed: int = 43) -> list[dict]:
    """
    Generate drifted air quality readings.
    Simulates a pollution event: elevated CO, NOx, and temperature shift.
    """
    np.random.seed(seed)
    base_time = datetime.now() - timedelta(hours=n)

    readings = []
    for i in range(n):
        reading = {
            "datetime": (base_time + timedelta(hours=i)).isoformat(),
            "CO_GT": float(np.random.uniform(3.0, 10.0) * drift_factor),
            "PT08_S1_CO": float(np.random.uniform(1200, 2500)),
            "NMHC_GT": float(np.random.uniform(100, 600)),
            "PT08_S2_NMHC": float(np.random.uniform(900, 2000)),
            "NOx_GT": float(np.random.uniform(200, 800) * drift_factor),
            "PT08_S3_NOx": float(np.random.uniform(200, 800)),
            "NO2_GT": float(np.random.uniform(100, 400)),
            "PT08_S4_NO2": float(np.random.uniform(1200, 2500)),
            "PT08_S5_O3": float(np.random.uniform(300, 1500)),
            "T": float(np.random.uniform(25, 45)),
            "RH": float(np.random.uniform(10, 40)),
            "AH": float(np.random.uniform(0.5, 2.0)),
        }
        readings.append(reading)

    return readings


def send_predictions(readings: list[dict], batch_size: int = 10):
    total = len(readings)
    successful = 0

    for i in range(0, total, batch_size):
        batch = readings[i : i + batch_size]
        payload = {"readings": batch}

        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            successful += len(batch)
            print(
                f"  Sent batch {i // batch_size + 1}: "
                f"{len(batch)} readings (total: {successful}/{total})"
            )
        except Exception as e:
            print(f"  Error sending batch: {e}")

        time.sleep(0.5)

    return successful


def main():
    parser = argparse.ArgumentParser(description="Simulate air quality data and drift")
    parser.add_argument("--normal", type=int, default=100, help="Number of normal readings")
    parser.add_argument("--drifted", type=int, default=100, help="Number of drifted readings")
    parser.add_argument(
        "--drift-factor", type=float, default=2.0, help="Drift multiplication factor"
    )
    parser.add_argument("--batch-size", type=int, default=10, help="API batch size")
    args = parser.parse_args()

    print("=" * 80)
    print("AIR QUALITY DRIFT SIMULATION")
    print("=" * 80)

    print(f"\nGenerating {args.normal} normal readings...")
    normal = generate_normal_readings(n=args.normal)
    print("Sending normal readings to API...")
    normal_sent = send_predictions(normal, batch_size=args.batch_size)
    print(f"Sent {normal_sent}/{args.normal} normal readings")

    print(f"\nGenerating {args.drifted} drifted readings (factor={args.drift_factor})...")
    drifted = generate_drifted_readings(n=args.drifted, drift_factor=args.drift_factor)
    print("Sending drifted readings to API...")
    drifted_sent = send_predictions(drifted, batch_size=args.batch_size)
    print(f"Sent {drifted_sent}/{args.drifted} drifted readings")

    print(f"\n{'=' * 80}")
    print("SIMULATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Total sent: {normal_sent + drifted_sent}")
    print("\nRun drift monitoring to detect the drift:")
    print("  python scripts/run_drift_monitoring.py --hours 1")


if __name__ == "__main__":
    main()
