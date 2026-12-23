"""Check that turbine clocks and ECMWF weather are aligned.

Uses the weather cached by training. Run from the project root after
``python -m src.train.train_model``: ``python -m training.check_clock``.
The best extra shift should be 0 for every year.
"""

from __future__ import annotations

import pandas as pd

from src.tools.weather_tool import HistoricalWeatherService
from src.train.build_train_set import build_train_set
from src.train.train_model import load_weather_for_scada

SHIFTS_HOURS = range(-8, 9)


def shift_scores(scada: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Correlate turbine and forecast wind per year for each extra clock shift."""
    keys = ["timestamp", "turbine_id"]
    forecast = weather[[*keys, "wind_speed_100m"]]
    scores = {}
    for shift in SHIFTS_HOURS:
        moved = scada[[*keys, "wind_speed"]].copy()
        moved["timestamp"] += pd.Timedelta(hours=shift)
        merged = moved.merge(forecast, on=keys)
        scores[shift] = {
            year: group["wind_speed"].corr(group["wind_speed_100m"])
            for year, group in merged.groupby(merged["timestamp"].dt.year)
        }
    return pd.DataFrame(scores).rename_axis("year")


if __name__ == "__main__":
    data = build_train_set()
    result = shift_scores(
        data, load_weather_for_scada(data, HistoricalWeatherService(offline=True))
    )
    print(result.round(3).to_string())
    print("\nBest extra shift, hours:")
    print(result.idxmax(axis=1).to_string())
