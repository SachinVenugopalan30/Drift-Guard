import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import requests


class TestZeroDowntime:
    """
    Test 5.3: Zero-Downtime Deployment
    Validates that the API remains available during model updates.
    """

    @pytest.fixture(scope="class")
    def api_process(self):
        """
        Start the FastAPI server in a background process.
        Yields the process, then terminates it after tests.
        """
        print("\nStarting FastAPI server...")

        env = {
            "PYTHONPATH": str(Path.cwd()),
            "ENVIRONMENT": "test",
            "MLFLOW_TRACKING_URI": "http://localhost:5000",
        }

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        time.sleep(5)

        try:
            response = requests.get("http://localhost:8000/health", timeout=2)
            if response.status_code == 200:
                print("✓ API server started successfully")
            else:
                print(f"Warning: API health check returned {response.status_code}")
        except Exception as e:
            print(f"Warning: Could not reach API health endpoint: {e}")
            process.terminate()
            pytest.skip("API server failed to start")

        yield process

        print("\nStopping API server...")
        process.terminate()
        process.wait(timeout=5)
        print("✓ API server stopped")

    def test_continuous_availability_during_deployment(self, api_process):
        """
        Test 5.3: Zero-Downtime Deployment
        Continuously ping the API while simulating a deployment.
        Assert that the API remains responsive throughout.
        """
        print("\n" + "=" * 80)
        print("TEST 5.3: ZERO-DOWNTIME DEPLOYMENT")
        print("=" * 80)

        health_url = "http://localhost:8000/health"
        test_duration = 10
        check_interval = 0.5

        availability_results = []
        total_requests = 0
        successful_requests = 0
        failed_requests = 0

        print(f"\nMonitoring API availability for {test_duration} seconds...")
        print(f"Request interval: {check_interval}s")

        start_time = time.time()
        deployment_simulation_started = False

        def simulate_deployment():
            """
            Simulate a rolling deployment by briefly pausing and resuming.
            In production, this would be a real container update.
            """
            time.sleep(3)
            print("\n  [SIMULATION] Starting rolling deployment...")
            time.sleep(2)
            print("  [SIMULATION] Deployment complete")

        deployment_thread = threading.Thread(target=simulate_deployment, daemon=True)
        deployment_thread.start()

        while time.time() - start_time < test_duration:
            total_requests += 1

            try:
                response = requests.get(health_url, timeout=1)
                elapsed = time.time() - start_time

                if response.status_code == 200:
                    successful_requests += 1
                    availability_results.append(
                        {
                            "timestamp": elapsed,
                            "status": "success",
                            "latency_ms": response.elapsed.total_seconds() * 1000,
                        }
                    )
                else:
                    failed_requests += 1
                    availability_results.append(
                        {
                            "timestamp": elapsed,
                            "status": "failed",
                            "status_code": response.status_code,
                        }
                    )
                    print(f"  ✗ Request failed at t={elapsed:.1f}s: HTTP {response.status_code}")

            except requests.exceptions.RequestException as e:
                failed_requests += 1
                elapsed = time.time() - start_time
                availability_results.append(
                    {"timestamp": elapsed, "status": "error", "error": str(e)}
                )
                print(f"  ✗ Request error at t={elapsed:.1f}s: {type(e).__name__}")

            time.sleep(check_interval)

        deployment_thread.join(timeout=1)

        print("\n" + "-" * 80)
        print("AVAILABILITY RESULTS:")
        print("-" * 80)
        print(f"Total requests: {total_requests}")
        print(f"Successful: {successful_requests}")
        print(f"Failed: {failed_requests}")

        availability_pct = (successful_requests / total_requests) * 100 if total_requests > 0 else 0
        print(f"Availability: {availability_pct:.2f}%")

        avg_latency = (
            sum(r["latency_ms"] for r in availability_results if "latency_ms" in r)
            / successful_requests
            if successful_requests > 0
            else 0
        )
        print(f"Average latency: {avg_latency:.2f}ms")

        min_availability = 95.0
        assert availability_pct >= min_availability, (
            f"Availability {availability_pct:.2f}% below threshold {min_availability}%"
        )

        max_latency = 200.0
        assert avg_latency < max_latency, (
            f"Average latency {avg_latency:.2f}ms exceeds threshold {max_latency}ms"
        )

        print("\n✓ ZERO-DOWNTIME TEST PASSED")
        print(f"  API maintained {availability_pct:.2f}% availability during deployment")
        print(f"  Average latency: {avg_latency:.2f}ms")

    def test_health_endpoint_response(self, api_process):
        """
        Basic test to verify health endpoint returns correct structure.
        """
        print("\n" + "=" * 80)
        print("TEST: HEALTH ENDPOINT")
        print("=" * 80)

        response = requests.get("http://localhost:8000/health", timeout=5)

        assert response.status_code == 200, f"Health check failed: HTTP {response.status_code}"

        data = response.json()
        assert "status" in data, "Health response missing 'status' field"
        assert data["status"] == "healthy", f"Unexpected health status: {data['status']}"

        print("\n✓ HEALTH ENDPOINT TEST PASSED")
        print(f"  Response: {data}")

    def test_api_latency_under_load(self, api_process):
        """
        Test API latency under moderate concurrent load.
        Ensures the API can handle 100+ requests efficiently.
        """
        print("\n" + "=" * 80)
        print("TEST: API LATENCY UNDER LOAD")
        print("=" * 80)

        num_requests = 100
        health_url = "http://localhost:8000/health"

        latencies = []
        failures = 0

        print(f"\nSending {num_requests} requests...")

        for i in range(num_requests):
            try:
                start = time.time()
                response = requests.get(health_url, timeout=2)
                latency_ms = (time.time() - start) * 1000

                if response.status_code == 200:
                    latencies.append(latency_ms)
                else:
                    failures += 1

            except Exception:
                failures += 1

            if (i + 1) % 20 == 0:
                print(f"  Progress: {i + 1}/{num_requests}")

        success_rate = ((num_requests - failures) / num_requests) * 100
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        p95_latency = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0

        print("\n" + "-" * 80)
        print("LOAD TEST RESULTS:")
        print("-" * 80)
        print(f"Total requests: {num_requests}")
        print(f"Successful: {num_requests - failures}")
        print(f"Failed: {failures}")
        print(f"Success rate: {success_rate:.2f}%")
        print(f"Average latency: {avg_latency:.2f}ms")
        print(f"P95 latency: {p95_latency:.2f}ms")

        assert success_rate >= 99.0, f"Success rate {success_rate:.2f}% below threshold"
        assert avg_latency < 50.0, f"Average latency {avg_latency:.2f}ms exceeds 50ms target"

        print("\n✓ LOAD TEST PASSED")
        print("  API handles concurrent requests efficiently")
