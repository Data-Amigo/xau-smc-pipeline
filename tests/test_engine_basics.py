"""ATR, sessions, Asian range and previous-day levels."""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from xau.engine.indicators import atr, true_range
from xau.engine.sessions import asian_ranges, in_window, previous_day_levels, session_labels, to_eat, trading_day
from xau.settings import SessionWindow


def bars(rows, start="2024-01-08 00:00", minutes=60):
    """rows = [(open, high, low, close), ...] on consecutive candles."""
    t = pd.date_range(start, periods=len(rows), freq=f"{minutes}min", tz="UTC")
    o, h, l_, c = zip(*rows, strict=True)
    return pd.DataFrame({"time_utc": t, "open": o, "high": h, "low": l_, "close": c})


def ts(s):
    return pd.Series(pd.to_datetime(s, utc=True))


# ---------------------------------------------------------------- ATR
def test_true_range_uses_previous_close_and_first_bar_uses_range():
    df = bars([(10, 12, 9, 11), (11, 11.5, 10.5, 11), (15, 16, 14.5, 15.5)])
    assert list(true_range(df)) == [3.0, 1.0, 5.0]           # 3rd bar gaps up: 16 - 11 = 5


def test_atr_is_simple_average_like_mt5():
    df = bars([(10, 11, 9, 10)] * 3 + [(10, 14, 6, 10)])        # TRs 2, 2, 2, 8
    a = atr(df, 3)
    assert np.isnan(a.iloc[1]) and a.iloc[2] == 2.0
    assert a.iloc[3] == pytest.approx(4.0)                      # (2 + 2 + 8) / 3
    w = atr(bars([(10, 11, 9, 10)] * 3 + [(10, 14, 6, 10)] * 2), 3)
    assert w.iloc[4] == pytest.approx(6.0)                      # SMA: (2 + 8 + 8) / 3; Wilder would give 5.33


# ---------------------------------------------------------------- trading day and windows
def test_sunday_evening_candles_belong_to_monday():
    days = trading_day(ts(["2024-01-07 22:00", "2024-01-08 01:00", "2024-01-05 21:00"]))
    assert [d.strftime("%a %d") for d in days] == ["Mon 08", "Mon 08", "Fri 05"]


LONDON = SessionWindow(tz="Europe/London", start=time(7), end=time(10))
NEW_YORK = SessionWindow(tz="America/New_York", start=time(7), end=time(10))
ASIAN = SessionWindow(tz="UTC", start=time(0), end=time(6))


@pytest.mark.parametrize("utc,london,new_york", [
    ("2024-01-15 07:00", True, False),     # winter: London 07:00-10:00 UTC = 10:00-13:00 EAT
    ("2024-01-15 10:00", False, False),    # end is exclusive
    ("2024-01-15 12:00", False, True),     # winter: New York 12:00-15:00 UTC = 15:00-18:00 EAT
    ("2024-07-15 06:00", True, False),     # summer: London 06:00-09:00 UTC
    ("2024-07-15 09:30", False, False),
    ("2024-07-15 11:00", False, True),     # summer: New York 11:00-14:00 UTC
    ("2024-03-15 11:00", False, True),     # US already on summer time, UK not yet (10-31 Mar)
    ("2024-03-15 07:00", True, False),
])
def test_session_windows_follow_each_markets_own_clock(utc, london, new_york):
    t = ts([utc])
    assert bool(in_window(t, LONDON).iloc[0]) is london
    assert bool(in_window(t, NEW_YORK).iloc[0]) is new_york


def test_session_labels_and_eat_display(cfg):
    t = ts(["2024-01-15 03:00", "2024-01-15 07:30", "2024-01-15 13:00", "2024-01-15 20:00"])
    assert list(session_labels(t, cfg.sessions)) == ["asian_range", "london", "new_york", None]
    assert to_eat(t).iloc[1].strftime("%H:%M") == "10:30"


# ---------------------------------------------------------------- Asian range and previous day
def test_asian_range_high_low_and_known_at_window_end():
    rows = [(100, 101, 99, 100)] * 6 + [(100, 120, 80, 100)]     # 00:00-05:00 inside, 06:00 outside
    rows[2] = (100, 104.5, 98, 101)
    rows[4] = (100, 101, 96.2, 99)
    ar = asian_ranges(bars(rows), ASIAN)
    assert len(ar) == 1
    assert ar.loc[0, "high"] == 104.5 and ar.loc[0, "low"] == 96.2        # the 06:00 candle is not counted
    assert ar.loc[0, "known_at"] == pd.Timestamp("2024-01-08 06:00", tz="UTC")


def test_monday_previous_day_is_friday_not_the_sunday_stub():
    fri = bars([(100, 110, 95, 100)] * 3, start="2024-01-05 18:00")
    sun = bars([(100, 101, 99, 100)], start="2024-01-07 23:00")            # Sunday reopen candle
    mon = bars([(100, 102, 98, 100)] * 3, start="2024-01-08 01:00")
    df = pd.concat([fri, sun, mon], ignore_index=True)
    lv = previous_day_levels(df, 60)
    monday = lv[lv["trading_day"] == pd.Timestamp("2024-01-08", tz="UTC")].iloc[0]
    assert monday["prev_day"] == pd.Timestamp("2024-01-05", tz="UTC")
    assert (monday["pdh"], monday["pdl"]) == (110, 95)
    assert monday["known_at"] == pd.Timestamp("2024-01-05 21:00", tz="UTC")  # close of Friday's last candle
