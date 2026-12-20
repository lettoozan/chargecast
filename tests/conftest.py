import joblib
import pytest

from chargecast.data import FEATURES, TARGET, generate
from chargecast.model import build_model


@pytest.fixture(scope="session")
def small_data():
    return generate(n_stations_per_type=1, seed=1)


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory, small_data):
    model = build_model(max_iter=30)
    model.fit(small_data[FEATURES], small_data[TARGET])
    path = tmp_path_factory.mktemp("models") / "model.joblib"
    joblib.dump(model, path)
    return path
