import pytest
from sklearn.metrics import mean_absolute_error

from chargecast.data import FEATURES, TARGET
from chargecast.model import build_model


@pytest.mark.parametrize("learning_rate", [0.05, 0.2])
def test_model_beats_naive_mean(small_data, learning_rate):
    """A data/model test: the model must be clearly better than predicting the mean."""
    shuffled = small_data.sample(frac=1, random_state=0)
    half = len(shuffled) // 2
    train, test = shuffled.iloc[:half], shuffled.iloc[half:]
    model = build_model(learning_rate=learning_rate, max_iter=50)
    model.fit(train[FEATURES], train[TARGET])
    model_mae = mean_absolute_error(test[TARGET], model.predict(test[FEATURES]))
    naive_mae = mean_absolute_error(test[TARGET], [train[TARGET].mean()] * len(test))
    assert model_mae < 0.6 * naive_mae


def test_prediction_shape(small_data):
    model = build_model(max_iter=10)
    model.fit(small_data[FEATURES], small_data[TARGET])
    assert model.predict(small_data[FEATURES].head(5)).shape == (5,)
