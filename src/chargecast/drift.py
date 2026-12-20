"""Data drift check (Module 8): compare production requests with training data.

Run on real logs:   uv run chargecast-drift
Demo with drift:    uv run chargecast-drift --demo
"""

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from scipy.stats import ks_2samp

from chargecast.data import generate

NUMERIC = ["hour", "day_of_week", "month", "temperature"]
app = typer.Typer(help="Detect data drift between training data and production requests.")


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.01
) -> pd.DataFrame:
    """Two-sample Kolmogorov-Smirnov test per numeric feature.

    A small p-value means the two distributions differ, i.e. the feature drifted.
    Note: per-feature tests can miss drift in the joint distribution.
    """
    rows = []
    for col in NUMERIC:
        stat, p_value = ks_2samp(reference[col], current[col])
        rows.append(
            {
                "feature": col,
                "reference_mean": round(reference[col].mean(), 2),
                "current_mean": round(current[col].mean(), 2),
                "ks_statistic": round(stat, 3),
                "p_value": round(p_value, 4),
                "drift": p_value < alpha,
            }
        )
    return pd.DataFrame(rows)


def _demo_current(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Fake 'production' traffic: a heat wave shifts temperatures by +12 C."""
    rng = np.random.default_rng(seed)
    sample = generate(n_stations_per_type=1, seed=seed).sample(n, random_state=seed)
    sample["temperature"] = sample["temperature"] + 12 + rng.normal(0, 1, n)
    return sample


@app.command()
def main(
    reference: Path = Path("data/raw/charging_sessions.csv"),
    current: Path = Path("logs/predictions.csv"),
    demo: bool = typer.Option(False, help="Use simulated drifted traffic instead of logs."),
    alpha: float = 0.01,
) -> None:
    ref = pd.read_csv(reference) if reference.exists() else generate()
    if demo:
        cur = _demo_current()
    elif current.exists():
        cur = pd.read_csv(current)
    else:
        raise typer.BadParameter(
            f"No production log at {current}. Call the API first or use --demo."
        )
    report = drift_report(ref, cur, alpha=alpha)
    typer.echo(report.to_string(index=False))
    drifted = report.loc[report.drift, "feature"].tolist()
    if drifted:
        typer.echo(f"\nDRIFT DETECTED in: {', '.join(drifted)} -> investigate / retrain")
        raise typer.Exit(code=1)
    typer.echo("\nNo drift detected.")


if __name__ == "__main__":
    app()
