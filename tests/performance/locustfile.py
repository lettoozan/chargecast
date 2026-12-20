"""Load test for the ChargeCast API (Module 7).

Start the API first, then run (20 users, 30 seconds, no web UI):
    uv run locust -f tests/performance/locustfile.py --headless -u 20 -r 5 -t 30s \
        --host http://127.0.0.1:8000
"""

import random

from locust import HttpUser, between, task


class ChargeCastUser(HttpUser):
    # each simulated user waits 0.1-0.5 s between requests
    wait_time = between(0.1, 0.5)

    @task(10)
    def predict(self) -> None:
        payload = {
            "station_type": random.choice(["city", "highway", "mall"]),
            "hour": random.randint(0, 23),
            "day_of_week": random.randint(0, 6),
            "month": random.randint(1, 12),
            "temperature": round(random.uniform(-5, 35), 1),
        }
        self.client.post("/predict", json=payload)

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
