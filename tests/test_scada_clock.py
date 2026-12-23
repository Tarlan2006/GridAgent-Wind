"""Turbine timestamps are UTC+6 and must be converted before joining weather."""

import numpy as np
import pandas as pd

from src.train.build_train_set import load_turbine_data, resample_hourly
from training.check_clock import shift_scores


def test_scada_clock_is_converted_to_utc(tmp_path):
    path = tmp_path / "turbine.csv"
    pd.DataFrame(
        {
            "timestamp": ["2023-07-01 06:00:00", "2025-07-01 06:00:00"],
            "wind_speed": [5.0, 6.0],
            "temperature": [20.0, 21.0],
            "power": [0.2, 0.3],
        }
    ).to_csv(path, index=False)

    timestamps = load_turbine_data(path, turbine_id=1)["timestamp"].tolist()

    # Same offset before and after Kazakhstan's 2024 time zone change.
    assert timestamps == [
        pd.Timestamp("2023-07-01 00:00", tz="UTC"),
        pd.Timestamp("2025-07-01 00:00", tz="UTC"),
    ]


def test_check_clock_finds_zero_shift_after_conversion(tmp_path):
    utc = pd.date_range("2025-07-01", periods=240, freq="1h", tz="UTC")
    wind = np.random.default_rng(0).uniform(3, 15, len(utc))
    path = tmp_path / "turbine.csv"
    pd.DataFrame(
        {
            "timestamp": (utc + pd.Timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S"),
            "wind_speed": wind,
            "temperature": 20.0,
            "power": wind / 15,
        }
    ).to_csv(path, index=False)
    scada = resample_hourly(load_turbine_data(path, turbine_id=1))
    weather = pd.DataFrame({"timestamp": utc, "turbine_id": 1, "wind_speed_100m": wind})

    assert shift_scores(scada, weather).idxmax(axis=1).loc[2025] == 0
