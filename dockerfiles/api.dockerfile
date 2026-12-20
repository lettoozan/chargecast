# API image (Module 7). Multi-stage build:
#   stage 1 installs dependencies and trains the model,
#   stage 2 copies only what is needed to serve it (smaller image).
#   docker build -f dockerfiles/api.dockerfile -t chargecast-api .
#   docker run --rm -p 8080:8080 chargecast-api
FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ src/
COPY configs/ configs/
RUN uv sync --frozen --no-dev --no-editable \
    && uv run --no-sync chargecast-train

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.joblib \
    PORT=8080
EXPOSE 8080
# Cloud Run passes the port in $PORT (default 8080).
CMD ["sh", "-c", "uvicorn chargecast.api:app --host 0.0.0.0 --port ${PORT}"]
