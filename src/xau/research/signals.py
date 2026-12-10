"""Signal definitions for the screening studies, fixed before measuring (2026-12-08).

Session drift (H1 candles). Peer-reviewed work finds gold rises outside Western trading hours and
falls during them (Blose & Gondhalekar 2014; Blose, Gondhalekar & Kort 2018, overnight vs day
returns in gold), and market commentary in 2026 reports the same Asia-up / West-down split.
* E1 Asian long : long from 00:00 UTC (Asian window open) to 06:00 UTC (its end)
* E2 West short : short from 07:00 London time (London open) to 17:00 New York time (US day end)
Each is measured from the close of the candle that closes exactly when the window opens.

Trend persistence (Donchian channel breakout = the Turtle entry; time-series momentum, Moskowitz,
Ooi & Pedersen 2012): long on the first close above the previous N candles' highest high, short on
the first close below their lowest low ("first" = the previous candle closed inside the channel).
* F20D / F55D on daily candles (built from H1 by trading day), F20H4 on H4.
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from xau.engine.indicators import atr
from xau.engine.sessions import trading_day
from xau.settings import SessionWindow

US_DAY_END = SessionWindow(tz="America/New_York", start=time(8, 0), end=time(17, 0))


def _local_moment(days: pd.Series, tz: str, clock: time) -> np.ndarray:
    """For each trading day (UTC midnight): that calendar date at `clock` in `tz`, as UTC int64 ns."""
    return np.array([
        pd.Timestamp.combine(d, clock).tz_localize(tz).tz_convert("UTC").value
        for d in days.dt.tz_convert(None).dt.date
    ], dtype="int64")


def window_signals(bars: pd.DataFrame, timeframe_minutes: int, open_at: tuple[str, time],
                   close_at: tuple[str, time]) -> tuple[np.ndarray, np.ndarray]:
    """One signal per trading day: the candle that closes exactly at `open_at` (tz, clock), plus,
    as a per-candle array, the index of the first candle at or after `close_at` that day.
    Days where no candle closes exactly at the open (holiday, gap) are skipped."""
    t = pd.DatetimeIndex(bars["time_utc"].reset_index(drop=True)).as_unit("ns")   # int64 ns on both sides
    close_ns = (t + pd.Timedelta(minutes=timeframe_minutes)).asi8
    days = pd.Series(pd.DatetimeIndex(trading_day(pd.Series(t)).drop_duplicates()))
    opens = _local_moment(days, *open_at)
    ends = _local_moment(days, *close_at)
    pos = np.searchsorted(close_ns, opens)
    ok = (pos < len(t)) & (close_ns[np.minimum(pos, len(t) - 1)] == opens)
    sig = pos[ok]
    end_idx = np.full(len(t), len(t))
    end_idx[sig] = np.searchsorted(t.asi8, ends[ok], side="left")
    keep = end_idx[sig] > sig + 1
    return sig[keep], end_idx


def asian_long(bars: pd.DataFrame, asian: SessionWindow, timeframe_minutes: int = 60):
    idx, end = window_signals(bars, timeframe_minutes, (asian.tz, asian.start), (asian.tz, asian.end))
    return idx, np.ones(len(idx)), end


def west_short(bars: pd.DataFrame, london: SessionWindow, timeframe_minutes: int = 60,
               us_end: SessionWindow = US_DAY_END):
    idx, end = window_signals(bars, timeframe_minutes, (london.tz, london.start), (us_end.tz, us_end.end))
    return idx, -np.ones(len(idx)), end


def daily_bars(h1: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """Daily candles from H1 by trading day (Sunday evening counts toward Monday), with ATR."""
    h1 = h1.reset_index(drop=True)
    df = h1.assign(trading_day=trading_day(h1["time_utc"]).to_numpy())
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "spread_points" in df:
        agg["spread_points"] = "median"
    d = df.groupby("trading_day", sort=True).agg(agg).reset_index().rename(columns={"trading_day": "time_utc"})
    d["atr"] = atr(d, atr_period)
    return d


def donchian_signals(bars: pd.DataFrame, n: int) -> tuple[np.ndarray, np.ndarray]:
    """First close beyond the previous n candles' highest high (+1) or lowest low (-1)."""
    hi = bars["high"].shift(1).rolling(n, min_periods=n).max()
    lo = bars["low"].shift(1).rolling(n, min_periods=n).min()
    c = bars["close"]
    up = (c > hi) & ~(c.shift(1) > hi.shift(1))
    dn = (c < lo) & ~(c.shift(1) < lo.shift(1))
    idx = np.flatnonzero((up | dn).to_numpy())
    return idx, np.where(up.to_numpy()[idx], 1.0, -1.0)
