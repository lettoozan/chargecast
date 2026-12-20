# Training image (Module 3): generates data, trains, writes the model to /app/models.
#   docker build -f dockerfiles/train.dockerfile -t chargecast-train .
#   docker run --rm -v "$(pwd)/models:/app/models" chargecast-train model.learning_rate=0.05
FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1) Dependencies first: this layer is cached until pyproject.toml / uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) Our code last: editing code does not re-install all dependencies.
COPY src/ src/
COPY configs/ configs/
RUN uv sync --frozen --no-dev

ENTRYPOINT ["uv", "run", "--no-sync", "chargecast-train"]
