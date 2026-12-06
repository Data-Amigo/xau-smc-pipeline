"""Fair value gaps (Master Spec: shared definitions).

A bullish FVG is a three-candle pattern where candle 3's low is above candle 1's high: price moved
so fast through candle 2 that the range between them was never traded. Bearish mirrors it
(candle 3's high below candle 1's low). The gap must be at least `fvg_min_atr` x ATR, measured
with the ATR before candle 2. An FVG is known when candle 3 closes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FVG_COLUMNS = ["mid_idx", "direction", "low", "high", "mid", "gap", "gap_atr", "known_idx"]


def find_fvgs(df: pd.DataFrame, atr_prev: np.ndarray, min_atr: float) -> pd.DataFrame:
    """All FVGs in the frame. mid_idx = candle 2; known_idx = candle 3 (its close makes it known).
    low/high are the edges of the untraded gap; mid is its midpoint (the A2/B limit price)."""
    n = len(df)
    if n < 3:
        return pd.DataFrame(columns=FVG_COLUMNS)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    m = np.arange(1, n - 1)
    ruler = atr_prev[m]
    frames = []
    for direction, bottom, top in (("bullish", high[m - 1], low[m + 1]), ("bearish", high[m + 1], low[m - 1])):
        gap = top - bottom
        with np.errstate(invalid="ignore"):
            ok = (gap > 0) & (gap >= min_atr * ruler - 1e-6)
        frames.append(pd.DataFrame({
            "mid_idx": m[ok], "direction": direction, "low": bottom[ok], "high": top[ok],
            "mid": (bottom[ok] + top[ok]) / 2, "gap": gap[ok], "gap_atr": gap[ok] / ruler[ok],
            "known_idx": m[ok] + 1,
        }))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["mid_idx", "direction"], kind="stable").reset_index(drop=True)[FVG_COLUMNS]
