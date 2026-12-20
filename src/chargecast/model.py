"""Model definition: one scikit-learn pipeline from raw features to kWh."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from chargecast.data import FEATURES


def build_model(
    learning_rate: float = 0.1, max_iter: int = 200, max_depth: int = 8, seed: int = 42
) -> Pipeline:
    """Encode station_type, pass numeric features through, then gradient boosting.

    Keeping preprocessing inside the pipeline means the API can send raw values
    and there is no training/serving skew.
    """
    preprocess = ColumnTransformer(
        [
            (
                "station",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["station_type"],
            )
        ],
        remainder="passthrough",
    )
    regressor = HistGradientBoostingRegressor(
        learning_rate=learning_rate, max_iter=max_iter, max_depth=max_depth, random_state=seed
    )
    pipeline = Pipeline([("preprocess", preprocess), ("regressor", regressor)])
    pipeline.set_output(transform="pandas")
    return pipeline


__all__ = ["FEATURES", "build_model"]
