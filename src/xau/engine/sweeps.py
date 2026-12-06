"""Sweep detection (Master Spec: shared definitions).

A sweep: a candle's wick goes beyond a live pool by at least `sweep_min_atr` and at most
`sweep_max_atr` x ATR, and the same candle closes back inside the level.

For each pool the engine finds the first candle that *decides* it:
* close beyond the level                       -> outcome "broken"   (a real breakout; pool used up)
* wick beyond by more than sweep_max_atr x ATR  -> outcome "overrun"  (went too far; pool used up, no sweep)
* wick beyond within the band, close inside     -> outcome "swept"    (a sweep event)
A poke smaller than sweep_min_atr x ATR decides nothing; the pool stays live.
If nothing decides it before it expires: "expired", or "open" when it is still live at the end of the data.

ATR is taken as it stood at the previous candle's close, so the sweep candle's own size does not
change the ruler it is measured with.

Naming: a sweep of a low takes sell-side liquidity and is a *bullish* setup candidate; a sweep of a
high takes buy-side liquidity and is *bearish*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Band edges are inclusive. Prices carry 3 decimals, so a micro tolerance stops float rounding
# (0.1 x 6.0 = 0.6000000000000001) from rejecting a sweep that is exactly on the edge.
EDGE_TOLERANCE = 1e-6

SWEEP_COLUMNS = [
    "pool_id", "kind", "side", "direction", "level", "origin_time", "idx", "time_utc", "known_at",
    "extreme", "close", "depth", "atr_ref", "depth_atr",
]


def resolve_pools(df: pd.DataFrame, pools: pd.DataFrame, atr_prev: np.ndarray, *, sweep_min_atr: float,
                  sweep_max_atr: float, timeframe_minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decide every pool. Returns (sweeps, pools with outcome columns added)."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    times = df["time_utc"].reset_index(drop=True)
    n = len(df)
    tf = pd.Timedelta(minutes=timeframe_minutes)

    outcome = np.empty(len(pools), dtype=object)
    decided_idx = np.full(len(pools), -1, dtype=np.int64)
    sweeps = []
    for row, p in enumerate(pools.itertuples(index=False)):
        a, e = int(p.active_idx), int(p.expire_idx)
        if a >= e:
            outcome[row] = "expired" if e < n else "open"
            continue
        level = p.level
        if p.side == "high":
            excursion = high[a:e] - level
            closed_beyond = close[a:e] > level
        else:
            excursion = level - low[a:e]
            closed_beyond = close[a:e] < level
        ruler = atr_prev[a:e]
        with np.errstate(invalid="ignore"):
            deep_enough = excursion >= sweep_min_atr * ruler - EDGE_TOLERANCE      # NaN ruler -> False
        decisive = closed_beyond | deep_enough
        if not decisive.any():
            outcome[row] = "expired" if e < n else "open"
            continue
        off = int(np.argmax(decisive))
        i = a + off
        decided_idx[row] = i
        if closed_beyond[off]:
            outcome[row] = "broken"
            continue
        if excursion[off] > sweep_max_atr * ruler[off] + EDGE_TOLERANCE:
            outcome[row] = "overrun"
            continue
        outcome[row] = "swept"
        extreme = high[i] if p.side == "high" else low[i]
        sweeps.append({
            "pool_id": p.pool_id, "kind": p.kind, "side": p.side,
            "direction": "bearish" if p.side == "high" else "bullish",
            "level": level, "origin_time": p.origin_time,
            "idx": i, "time_utc": times.iloc[i], "known_at": times.iloc[i] + tf,
            "extreme": extreme, "close": close[i], "depth": excursion[off], "atr_ref": ruler[off],
            "depth_atr": excursion[off] / ruler[off],
        })

    resolved = pools.copy()
    resolved["outcome"] = outcome
    resolved["decided_idx"] = decided_idx
    out = pd.DataFrame(sweeps, columns=SWEEP_COLUMNS)
    if not out.empty:
        out = out.sort_values(["idx", "pool_id"], kind="stable").reset_index(drop=True)
    return out, resolved
