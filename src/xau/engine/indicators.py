"""Price indicators used by the detectors.

Every function takes a bar frame (columns time_utc, open, high, low, close; one row per candle,
oldest first) and returns a Series aligned to it. A value at row i uses only rows 0..i, so it is
known when candle i closes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """Largest of: high - low, |high - previous close|, |low - previous close|.
    The first candle has no previous close, so it uses high - low."""
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1, skipna=True).rename("tr")


def atr(df: pd.DataFrame, period: int) -> pd.Series:
    """Average true range as MetaTrader 5's built-in ATR computes it: a simple moving average of
    the true range over `period` candles. NaN until `period` candles exist, so values match the
    ATR line on the MT5 chart (TradingView's default uses Wilder smoothing and reads differently)."""
    return true_range(df).rolling(period, min_periods=period).mean().rename("atr")


def previous_value(series: pd.Series) -> np.ndarray:
    """The value as it stood at the previous candle's close (NaN for the first candle).
    Used to measure a candle against conditions before it, not including itself."""
    return series.shift(1).to_numpy(dtype=float)
