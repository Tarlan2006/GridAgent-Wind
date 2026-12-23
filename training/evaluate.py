"""Score simple baselines on the January 2026 holdout used for the LightGBM model.

Needs only the SCADA files in ``data/``: no weather, no network, no trained model.
Run from the project root: ``python -m training.evaluate``
"""

from __future__ import annotations

import pandas as pd

from src.train.build_train_set import build_train_set
from src.train.train_model import (
    TARGET_COLUMN,
    TRAIN_END_EXCLUSIVE,
    VALIDATION_END_EXCLUSIVE,
    _metrics,
)

# A forecast issued on day D at 12:00 covers D+1, so the newest value known for
# every target hour is the one from the same hour two days earlier.
PERSISTENCE_LAG_HOURS = 48


def score_baselines(scada: pd.DataFrame) -> pd.DataFrame:
    """Return MAE and RMSE of each baseline; constants use pre-2026 data only."""
    power = scada.pivot(index="timestamp", columns="turbine_id", values=TARGET_COLUMN)
    power = power.asfreq("1h")
    history = power.loc[power.index < TRAIN_END_EXCLUSIVE]
    in_holdout = (power.index >= TRAIN_END_EXCLUSIVE) & (
        power.index < VALIDATION_END_EXCLUSIVE
    )
    actual = power.loc[in_holdout]

    forecasts = {
        "historical median": actual * 0 + history.median(),
        "historical mean": actual * 0 + history.mean(),
        "same hour two days earlier": power.shift(PERSISTENCE_LAG_HOURS).loc[in_holdout],
    }
    rows = []
    for name, forecast in forecasts.items():
        pairs = pd.DataFrame({"y": actual.stack(), "f": forecast.stack()}).dropna()
        rows.append({"baseline": name, "hours": len(pairs), **_metrics(pairs["y"], pairs["f"])})
    return pd.DataFrame(rows).set_index("baseline")


if __name__ == "__main__":
    print(score_baselines(build_train_set()).round(4).to_string())
