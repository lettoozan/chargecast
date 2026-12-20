"""Synthetic EV charging data.

No real company data is used. We simulate one year of hourly charging demand for
stations of three types. Each type has its own daily pattern, and weekends and
temperature change the demand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import typer

FEATURES = ["station_type", "hour", "day_of_week", "month", "temperature"]
TARGET = "energy_kwh"
STATION_TYPES = ["city", "highway", "mall"]

app = typer.Typer(help="Generate the synthetic charging dataset.")


def _hourly_profile(station_type: str, hour: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    """Relative demand (0-1) for each hour of the day, by station type."""
    if station_type == "city":
        # commuters: morning and evening peaks on weekdays
        peaks = np.exp(-((hour - 8) ** 2) / 4) + 1.2 * np.exp(-((hour - 18) ** 2) / 6)
        return 0.15 + peaks * np.where(weekend, 0.6, 1.0)
    if station_type == "highway":
        # travellers: broad daytime demand, busier on weekends
        return 0.1 + np.exp(-((hour - 14) ** 2) / 20) * np.where(weekend, 1.4, 1.0)
    # mall: shopping hours, much busier on weekends
    return 0.05 + np.exp(-((hour - 16) ** 2) / 10) * np.where(weekend, 1.6, 0.8)


def generate(n_stations_per_type: int = 3, year: int = 2025, seed: int = 42) -> pd.DataFrame:
    """Return one row per station per hour with features and the kWh target."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    hour = timestamps.hour.to_numpy()
    dow = timestamps.day_of_week.to_numpy()
    month = timestamps.month.to_numpy()
    weekend = dow >= 5

    frames = []
    for station_type in STATION_TYPES:
        for station in range(n_stations_per_type):
            # seasonal temperature (Istanbul-like) + daily swing + noise
            temperature = (
                15
                - 10 * np.cos(2 * np.pi * (timestamps.day_of_year.to_numpy() - 15) / 365)
                + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
                + rng.normal(0, 2, len(timestamps))
            )
            capacity = {"city": 60, "highway": 150, "mall": 90}[station_type]
            profile = _hourly_profile(station_type, hour, weekend)
            # cold weather -> more energy per session (battery heating), summer trips -> highway
            weather = 1 + 0.01 * np.clip(10 - temperature, 0, None)
            season = 1 + (0.25 if station_type == "highway" else 0.05) * np.isin(month, [7, 8])
            demand = capacity * profile * weather * season
            demand = np.clip(demand + rng.normal(0, 0.08 * capacity, len(demand)), 0, None)
            frames.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamps,
                        "station_id": f"{station_type}-{station + 1}",
                        "station_type": station_type,
                        "hour": hour,
                        "day_of_week": dow,
                        "month": month,
                        "temperature": temperature.round(1),
                        TARGET: demand.round(2),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


@app.command()
def main(
    output: Path = Path("data/raw/charging_sessions.csv"),
    n_stations_per_type: int = 3,
    seed: int = 42,
) -> None:
    """Generate the dataset and save it as CSV."""
    df = generate(n_stations_per_type=n_stations_per_type, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    typer.echo(f"Saved {len(df):,} rows to {output}")


if __name__ == "__main__":
    app()
