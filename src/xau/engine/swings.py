"""Swing highs and lows (Master Spec: shared definitions).

A swing high is a candle whose high is the highest of the N candles on each side; a swing low
mirrors it. A swing can only be known once the N candles after it have closed, so every swing
carries `known_at` (close of the confirming candle). Nothing may use a swing before that time:
this is what keeps the backtest free of look-ahead.

Ties: the left side must be strictly lower (higher for lows) and the right side may be equal.
On a flat double top inside the window, the first candle is the swing and the second is not;
two separate equal highs further apart are both swings (and may form an equal-highs pool).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SWING_COLUMNS = ["idx", "time_utc", "side", "price", "confirm_idx", "known_at"]


def _side_extremes(values: pd.Series, n: int, how: str) -> tuple[pd.Series, pd.Series]:
    """Max (or min) of the n values before and the n values after each row (NaN near the edges)."""
    left = values.shift(1).rolling(n, min_periods=n)
    right = values[::-1].shift(1).rolling(n, min_periods=n)
    if how == "max":
        return left.max(), right.max()[::-1]
    return left.min(), right.min()[::-1]


def find_swings(df: pd.DataFrame, n: int, timeframe_minutes: int) -> pd.DataFrame:
    """All confirmed swing highs and lows, oldest first.

    Columns: idx (row of the swing candle), time_utc, side ('high'|'low'), price, confirm_idx
    (row whose close confirms it = idx + n), known_at (close time of that candle).
    """
    if len(df) < 2 * n + 1:
        return pd.DataFrame(columns=SWING_COLUMNS)
    high, low = df["high"].reset_index(drop=True), df["low"].reset_index(drop=True)
    left_hi, right_hi = _side_extremes(high, n, "max")
    left_lo, right_lo = _side_extremes(low, n, "min")
    is_high = (high > left_hi) & (high >= right_hi)
    is_low = (low < left_lo) & (low <= right_lo)

    times = df["time_utc"].reset_index(drop=True)
    tf = pd.Timedelta(minutes=timeframe_minutes)
    frames = []
    for side, mask, prices in (("high", is_high, high), ("low", is_low, low)):
        idx = np.flatnonzero(mask.to_numpy())
        frames.append(pd.DataFrame({
            "idx": idx,
            "time_utc": times.iloc[idx].to_numpy(),
            "side": side,
            "price": prices.iloc[idx].to_numpy(dtype=float),
            "confirm_idx": idx + n,
            "known_at": (times.iloc[idx + n] + tf).to_numpy(),
        }))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["confirm_idx", "side"], kind="stable").reset_index(drop=True)[SWING_COLUMNS]
