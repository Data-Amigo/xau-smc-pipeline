"""Trading days, session windows and the session-based levels (Asian range, previous day high/low).

* Times are stored in UTC. Each session window is defined in its own market's local clock
  (London in Europe/London, New York in America/New_York), so daylight saving follows the real
  calendar, including the weeks each spring and autumn when the UK and US clocks disagree.
* Trading day = the broker day, 00:00-24:00 UTC (03:00 EAT). Gold reopens on Sunday evening;
  those few Sunday candles count toward Monday, so Monday's "previous day" is Friday.
* A candle belongs to a window when its open time falls inside it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.settings import Sessions, SessionWindow

EAT = "Africa/Nairobi"
SESSION_NAMES = ("asian_range", "london", "new_york")


def trading_day(times: pd.Series) -> pd.Series:
    """The trading day (UTC midnight) each candle belongs to. Sunday candles move to Monday."""
    day = times.dt.floor("D")
    return day.where(times.dt.day_of_week != 6, day + pd.Timedelta(days=1)).rename("trading_day")


def to_eat(times: pd.Series) -> pd.Series:
    """Nairobi time, for display only (the engine works in UTC)."""
    return times.dt.tz_convert(EAT)


def in_window(times: pd.Series, window: SessionWindow) -> pd.Series:
    """True for candles whose open time is inside the window on that market's local clock."""
    local = times.dt.tz_convert(window.tz)
    minutes = local.dt.hour * 60 + local.dt.minute
    start = window.start.hour * 60 + window.start.minute
    end = window.end.hour * 60 + window.end.minute
    return (minutes >= start) & (minutes < end)


def session_labels(times: pd.Series, sessions: Sessions) -> pd.Series:
    """'asian_range', 'london', 'new_york' or None for each candle. The windows do not overlap."""
    labels = np.full(len(times), None, dtype=object)
    for name in SESSION_NAMES:
        labels[in_window(times, getattr(sessions, name)).to_numpy()] = name
    return pd.Series(labels, index=times.index, dtype=object, name="session")


def window_end_utc(days: pd.Series, window: SessionWindow) -> pd.Series:
    """For each trading day (UTC midnight), the moment the window closes, in UTC."""
    local_dates = days.dt.tz_convert(None).dt.date
    return pd.Series(
        [pd.Timestamp.combine(d, window.end).tz_localize(window.tz).tz_convert("UTC") for d in local_dates],
        index=days.index,
    )


def window_end_index(times: pd.Series, window: SessionWindow) -> np.ndarray:
    """For each candle: the index of the first candle at or after its trading day's window end
    (len(times) when the data ends first). Used for the end-of-session time exit."""
    t = times.reset_index(drop=True)
    days = trading_day(t)
    unique_days = days.drop_duplicates()
    ends = pd.Series(window_end_utc(unique_days, window).to_numpy(), index=unique_days.to_numpy())
    end_per_candle = pd.DatetimeIndex(ends.reindex(days.to_numpy()).to_numpy()).as_unit("ns")
    # compare in one unit: pandas may store times in us or ns, and asi8 counts in the stored unit
    return np.searchsorted(pd.DatetimeIndex(t).as_unit("ns").asi8, end_per_candle.asi8, side="left")


def asian_ranges(df: pd.DataFrame, window: SessionWindow) -> pd.DataFrame:
    """High and low of the Asian window for each trading day.

    Columns: trading_day, high, low, known_at (the window's end, when the range is complete).
    """
    if df.empty:
        return pd.DataFrame(columns=["trading_day", "high", "low", "known_at"])
    inside = df[in_window(df["time_utc"], window)]
    days = trading_day(inside["time_utc"])
    out = (inside.assign(trading_day=days).groupby("trading_day", sort=True)
           .agg(high=("high", "max"), low=("low", "min")).reset_index())
    out["known_at"] = window_end_utc(out["trading_day"], window).to_numpy()
    return out


def previous_day_levels(df: pd.DataFrame, timeframe_minutes: int) -> pd.DataFrame:
    """Previous trading day's high and low (PDH/PDL), for each trading day that has candles.

    Columns: trading_day, prev_day, pdh, pdl, known_at (close of the previous day's last candle).
    """
    cols = ["trading_day", "prev_day", "pdh", "pdl", "known_at"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    tf = pd.Timedelta(minutes=timeframe_minutes)
    daily = (df.assign(trading_day=trading_day(df["time_utc"])).groupby("trading_day", sort=True)
             .agg(high=("high", "max"), low=("low", "min"), last_open=("time_utc", "max")).reset_index())
    out = pd.DataFrame({
        "trading_day": daily["trading_day"],
        "prev_day": daily["trading_day"].shift(1),
        "pdh": daily["high"].shift(1),
        "pdl": daily["low"].shift(1),
        "known_at": daily["last_open"].shift(1) + tf,
    })
    return out.dropna(subset=["pdh"]).reset_index(drop=True)[cols]


__all__ = [
    "EAT", "SESSION_NAMES", "asian_ranges", "in_window", "previous_day_levels",
    "session_labels", "to_eat", "window_end_index", "trading_day", "window_end_utc",
]
