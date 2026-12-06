"""Liquidity pools: price levels where stop orders are likely to rest (Master Spec: shared definitions).

Kinds of pool:
* swing_high / swing_low  - confirmed swings, live for `pool_lookback_bars` candles after the swing
* equal_highs / equal_lows - two swings within `equal_level_tolerance_atr` x ATR, with no price beyond
  them in between; the level is the outer of the two
* asian_high / asian_low  - the Asian window's range, live from the window's end to the end of the day
* pdh / pdl               - previous trading day's high/low, live for the whole trading day
* round_high / round_low  - round numbers (every `round_number_step`, e.g. $10), where stop orders
  cluster (Osler 2002, 2005). A level is live once price has stayed clear of it for
  `round_number_rearm_candles`; the next candle that touches it decides it. A level price keeps
  chopping through is not live: it holds no fresh stops.

Every pool has `active_idx` (first candle allowed to interact with it, i.e. the first candle that
opens at or after the moment the level is known) and `expire_idx` (first candle that may no longer
use it; len(df) when it is still live at the end of the data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.engine.sessions import asian_ranges, previous_day_levels, trading_day
from xau.settings import SessionWindow

POOL_COLUMNS = ["kind", "side", "level", "origin_time", "known_at", "active_idx", "expire_idx"]


def _first_index_at_or_after(times: pd.Series, moments) -> np.ndarray:
    """Row of the first candle whose open time is >= each moment (len(times) when none)."""
    return np.searchsorted(times.to_numpy(), pd.DatetimeIndex(moments).to_numpy(), side="left")


def swing_pools(df: pd.DataFrame, swings: pd.DataFrame, lookback_bars: int) -> pd.DataFrame:
    if swings.empty:
        return pd.DataFrame(columns=POOL_COLUMNS)
    n = len(df)
    return pd.DataFrame({
        "kind": "swing_" + swings["side"],
        "side": swings["side"],
        "level": swings["price"].astype(float),
        "origin_time": swings["time_utc"],
        "known_at": swings["known_at"],
        "active_idx": swings["confirm_idx"] + 1,
        "expire_idx": np.minimum(swings["idx"] + lookback_bars + 1, n),
    })[POOL_COLUMNS]


def equal_level_pools(df: pd.DataFrame, swings: pd.DataFrame, atr_values: np.ndarray,
                      tolerance_atr: float, lookback_bars: int) -> pd.DataFrame:
    """Pairs of swings on the same side, close in price, with nothing traded beyond them in between."""
    rows = []
    n = len(df)
    high, low = df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float)
    for side in ("high", "low"):
        s = swings[swings["side"] == side].sort_values("idx")
        idxs, prices = s["idx"].to_numpy(), s["price"].to_numpy(dtype=float)
        known, confirm, times = s["known_at"].to_numpy(), s["confirm_idx"].to_numpy(), s["time_utc"].to_numpy()
        for j in range(1, len(s)):
            tol = tolerance_atr * atr_values[idxs[j]]
            if not np.isfinite(tol):
                continue
            for k in range(j - 1, -1, -1):                     # most recent earlier swing first
                if idxs[j] - idxs[k] > lookback_bars:
                    break
                if abs(prices[j] - prices[k]) > tol:
                    continue
                level = max(prices[j], prices[k]) if side == "high" else min(prices[j], prices[k])
                between = slice(idxs[k] + 1, idxs[j])
                taken = (high[between] > level).any() if side == "high" else (low[between] < level).any()
                if taken:
                    continue
                rows.append({
                    "kind": f"equal_{side}s", "side": side, "level": level, "origin_time": times[j],
                    "known_at": known[j], "active_idx": confirm[j] + 1,
                    "expire_idx": min(idxs[j] + lookback_bars + 1, n),
                })
                break
    return pd.DataFrame(rows, columns=POOL_COLUMNS)


def session_pools(df: pd.DataFrame, asian_window: SessionWindow, timeframe_minutes: int) -> pd.DataFrame:
    """Asian range high/low and previous day high/low pools."""
    if df.empty:
        return pd.DataFrame(columns=POOL_COLUMNS)
    times = df["time_utc"].reset_index(drop=True)
    days = trading_day(times)
    n = len(df)
    # first candle of each trading day, and first candle of the next trading day
    day_first = pd.Series(np.arange(n)).groupby(days.to_numpy()).min()
    day_next = pd.Series(np.arange(n)).groupby(days.to_numpy()).max() + 1

    frames = []
    # The Asian range needs candles that fit inside its window (M5..H1 for 00:00-06:00). An H4 candle
    # opening at 04:00 runs to 08:00, so its high/low would leak London prices into the range.
    fits = all((t.hour * 60 + t.minute) % timeframe_minutes == 0 for t in (asian_window.start, asian_window.end))
    ar = asian_ranges(df, asian_window) if fits else pd.DataFrame()
    if not ar.empty:
        active = _first_index_at_or_after(times, ar["known_at"])
        expire = day_next.reindex(ar["trading_day"].to_numpy()).to_numpy()
        keep = active < expire                                   # the day still has candles after the window
        for side, col in (("high", "high"), ("low", "low")):
            frames.append(pd.DataFrame({
                "kind": f"asian_{side}", "side": side, "level": ar[col].astype(float),
                "origin_time": ar["trading_day"], "known_at": ar["known_at"],
                "active_idx": active, "expire_idx": expire,
            })[keep])

    pd_levels = previous_day_levels(df, timeframe_minutes)
    if not pd_levels.empty:
        active = day_first.reindex(pd_levels["trading_day"].to_numpy()).to_numpy()
        expire = day_next.reindex(pd_levels["trading_day"].to_numpy()).to_numpy()
        for side, kind, col in (("high", "pdh", "pdh"), ("low", "pdl", "pdl")):
            frames.append(pd.DataFrame({
                "kind": kind, "side": side, "level": pd_levels[col].astype(float),
                "origin_time": pd_levels["prev_day"], "known_at": pd_levels["known_at"],
                "active_idx": active, "expire_idx": expire,
            }))
    if not frames:
        return pd.DataFrame(columns=POOL_COLUMNS)
    return pd.concat(frames, ignore_index=True)[POOL_COLUMNS]


def round_number_pools(df: pd.DataFrame, step: float, rearm: int, timeframe_minutes: int) -> pd.DataFrame:
    """Round-number levels that price has stayed clear of for `rearm` candles."""
    n = len(df)
    if n == 0 or step <= 0:
        return pd.DataFrame(columns=POOL_COLUMNS)
    lo, hi = df["low"].to_numpy(dtype=float), df["high"].to_numpy(dtype=float)
    times = df["time_utc"].reset_index(drop=True)
    tf = pd.Timedelta(minutes=timeframe_minutes)
    rows = []
    for level in np.arange(np.ceil(lo.min() / step) * step, hi.max() + step, step):
        clear = ~((lo <= level) & (hi >= level))
        edges = np.diff(np.concatenate([[0], clear.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)   # ends exclusive
        for s, e in zip(starts, ends, strict=True):
            if e - s < rearm:
                continue
            a = s + rearm
            side = "high" if hi[s] < level else "low"          # level above price holds buy stops
            rows.append({
                "kind": f"round_{side}", "side": side, "level": float(level), "origin_time": times.iloc[s],
                "known_at": times.iloc[a - 1] + tf, "active_idx": a, "expire_idx": min(e + 1, n),
            })
    return pd.DataFrame(rows, columns=POOL_COLUMNS)


def build_pools(df: pd.DataFrame, swings: pd.DataFrame, atr_values: np.ndarray, *, tolerance_atr: float,
                lookback_bars: int, asian_window: SessionWindow, timeframe_minutes: int,
                round_step: float | None = None, round_rearm: int = 8) -> pd.DataFrame:
    """Every pool for this frame, sorted by when it becomes usable."""
    parts = [
        swing_pools(df, swings, lookback_bars),
        equal_level_pools(df, swings, atr_values, tolerance_atr, lookback_bars),
        session_pools(df, asian_window, timeframe_minutes),
    ]
    if round_step:
        parts.append(round_number_pools(df, round_step, round_rearm, timeframe_minutes))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["pool_id", *POOL_COLUMNS])
    pools = pd.concat(parts, ignore_index=True)
    pools["active_idx"] = pools["active_idx"].astype(int)
    pools["expire_idx"] = pools["expire_idx"].astype(int)
    pools = pools.sort_values(["active_idx", "kind", "level"], kind="stable").reset_index(drop=True)
    pools.insert(0, "pool_id", np.arange(len(pools)))
    return pools
