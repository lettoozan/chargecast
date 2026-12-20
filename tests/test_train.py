import json

from omegaconf import OmegaConf

from chargecast.train import run


def test_training_run_saves_model_and_beats_baseline(tmp_path):
    cfg = OmegaConf.create(
        {
            "seed": 3,
            "data": {"path": str(tmp_path / "data.csv"), "test_size": 0.2},
            "model": {"learning_rate": 0.1, "max_iter": 50, "max_depth": 6},
            "output": {"model_path": str(tmp_path / "model.joblib")},
        }
    )
    metrics = run(cfg)
    assert (tmp_path / "data.csv").exists()  # data generated when missing
    assert (tmp_path / "model.joblib").exists()
    assert metrics["mae"] < metrics["baseline_mae"]
    json.dumps(metrics)  # metrics must be serialisable for logging
