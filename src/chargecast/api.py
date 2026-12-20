"""REST API that serves the model (Module 7) with monitoring (Module 8).

Run locally:  uv run uvicorn chargecast.api:app --reload
Web page:     http://127.0.0.1:8000/
Docs:         http://127.0.0.1:8000/docs
Metrics:      http://127.0.0.1:8000/metrics
"""

import csv
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

from chargecast.data import FEATURES

# A dedicated registry keeps /metrics limited to our own metrics.
REGISTRY = CollectorRegistry()
REQUESTS = Counter("prediction_requests_total", "Prediction requests", registry=REGISTRY)
ERRORS = Counter("prediction_errors_total", "Failed predictions", registry=REGISTRY)
LATENCY = Histogram("prediction_latency_seconds", "Time spent on one prediction", registry=REGISTRY)
PREDICTED_KWH = Histogram(
    "predicted_kwh",
    "Distribution of predicted kWh",
    buckets=(5, 10, 20, 40, 60, 80, 100, 150, 200),
    registry=REGISTRY,
)


class ChargingRequest(BaseModel):
    """Input for one forecast. Type hints drive validation and the /docs page."""

    station_type: Literal["city", "highway", "mall"]
    hour: int = Field(ge=0, le=23, description="Hour of day, 0-23")
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday, 6 = Sunday")
    month: int = Field(ge=1, le=12)
    temperature: float = Field(ge=-30, le=50, description="Celsius")


class Prediction(BaseModel):
    expected_kwh: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request.
    model_path = Path(os.environ.get("MODEL_PATH", "models/model.joblib"))
    app.state.model = joblib.load(model_path)
    app.state.log_path = Path(os.environ.get("PREDICTION_LOG", "logs/predictions.csv"))
    yield
    app.state.model = None


app = FastAPI(title="ChargeCast", version="0.1.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app(registry=REGISTRY))


def _log_request(path: Path, request: ChargingRequest, kwh: float) -> None:
    """Append every request + prediction; the drift check reads this file later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", *FEATURES, "expected_kwh"])
        row = request.model_dump()
        writer.writerow([datetime.now(UTC).isoformat(), *[row[c] for c in FEATURES], kwh])


# Simple web page (static HTML + JavaScript) that calls /predict from the browser.
INDEX_HTML = (files("chargecast") / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return INDEX_HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(request: ChargingRequest) -> Prediction:
    REQUESTS.inc()
    start = time.perf_counter()
    try:
        x = pd.DataFrame([request.model_dump()])[FEATURES]
        kwh = max(0.0, float(app.state.model.predict(x)[0]))
    except Exception as exc:  # report, count, and return a clean 500
        ERRORS.inc()
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    LATENCY.observe(time.perf_counter() - start)
    PREDICTED_KWH.observe(kwh)
    _log_request(app.state.log_path, request, round(kwh, 2))
    return Prediction(expected_kwh=round(kwh, 2))
