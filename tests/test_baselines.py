"""Baselines must use only values known when the forecast is issued."""

import pandas as pd
import pytest

from training.evaluate import score_baselines


def test_baselines_do_not_use_holdout_values():
    hours = pd.date_range("2025-12-01", "2026-01-31 23:00", freq="1h", tz="UTC")
    power = [0.2 if hour < pd.Timestamp("2026-01-01", tz="UTC") else 0.6 for hour in hours]
    scada = pd.concat(
        [pd.DataFrame({"timestamp": hours, "turbine_id": t, "power": power}) for t in (1, 2)]
    )

    scores = score_baselines(scada)

    assert scores.loc["historical median", "mae"] == pytest.approx(0.4)
    assert scores.loc["historical mean", "mae"] == pytest.approx(0.4)
    # Only the first 48 of 744 January hours still see December values.
    assert scores.loc["same hour two days earlier", "mae"] == pytest.approx(0.4 * 48 / 744)
