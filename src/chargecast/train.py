"""Train and evaluate the model. Hydra handles all configuration (Module 3).

Run:        uv run chargecast-train
Override:   uv run chargecast-train model.learning_rate=0.05 seed=7
Each run writes its resolved config and metrics to outputs/<date>/<time>/.
"""

import json
import logging
import time
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from chargecast.data import FEATURES, TARGET, generate
from chargecast.model import build_model

log = logging.getLogger(__name__)

# configs/ lives at the repository root (two levels above this file).
# Fallback to ./configs when the package is installed elsewhere (e.g. in Docker).
_REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
CONFIG_DIR = str(_REPO_CONFIGS if _REPO_CONFIGS.exists() else Path.cwd() / "configs")


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run(cfg: DictConfig) -> dict[str, float]:
    data_path = Path(cfg.data.path)
    if not data_path.exists():
        log.info("No dataset at %s, generating it with seed %s", data_path, cfg.seed)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate(seed=cfg.seed).to_csv(data_path, index=False)
    df = pd.read_csv(data_path)

    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=cfg.data.test_size, random_state=cfg.seed
    )

    model = build_model(
        learning_rate=cfg.model.learning_rate,
        max_iter=cfg.model.max_iter,
        max_depth=cfg.model.max_depth,
        seed=cfg.seed,
    )
    start = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - start

    metrics = evaluate(y_test, model.predict(x_test))
    # Baseline: average demand per station type and hour. The model must beat this.
    baseline_table = (
        pd.concat([x_train, y_train], axis=1).groupby(["station_type", "hour"])[TARGET].mean()
    )
    baseline_pred = baseline_table.loc[
        list(zip(x_test.station_type, x_test.hour, strict=True))
    ].to_numpy()
    metrics["baseline_mae"] = float(mean_absolute_error(y_test, baseline_pred))
    metrics["train_seconds"] = round(train_seconds, 2)

    model_path = Path(cfg.output.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    # Save metrics next to Hydra's copy of the config, so every run is traceable.
    run_dir = Path(HydraConfig.get().runtime.output_dir) if HydraConfig.initialized() else None
    if run_dir is not None:
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))
    log.info("Metrics: %s", metrics)
    log.info("Model saved to %s", model_path)
    return metrics


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
