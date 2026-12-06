"""Signal study: forward moves, MFE / MAE and edge ratio on paths we can check by hand."""

import numpy as np
import pandas as pd
import pytest

from xau.research.signal_study import breakdowns, excursion_percentiles, measure, random_signals, summarize


def path(closes, spread=0.5, atr=2.0, start="2024-01-15 07:00", minutes=15):
    t = pd.date_range(start, periods=len(closes), freq=f"{minutes}min", tz="UTC")
    c = np.array(closes, dtype=float)
    return pd.DataFrame({"time_utc": t, "open": c, "high": c + spread, "low": c - spread, "close": c,
                         "atr": atr, "session": "london", "spread_points": 200})


def test_moves_mfe_mae_in_atr_for_long_and_short():
    df = path([100, 101, 103, 102, 99, 104, 105, 106, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95])
    ends = np.full(len(df), 10)
    m = measure(df, np.array([0, 0]), np.array([1.0, -1.0]), 15, ends)
    long, short = m.iloc[0], m.iloc[1]
    assert long["move_15"] == pytest.approx(0.5) and short["move_15"] == pytest.approx(-0.5)   # 101 vs 100, ATR 2
    assert long["mfe_60"] == pytest.approx((103.5 - 100) / 2)                                  # highest high 103.5
    assert long["mae_60"] == pytest.approx((100 - 98.5) / 2)                                   # lowest low 98.5
    assert short["mfe_60"] == long["mae_60"] and short["mae_60"] == long["mfe_60"]
    assert long["move_session_end"] == pytest.approx((103 - 100) / 2)                         # last candle before idx 10


def test_horizons_shorter_than_the_timeframe_are_left_out():
    df = path(list(range(100, 130)), minutes=60)
    m = measure(df, np.array([0]), np.array([1.0]), 60, np.full(len(df), 20))
    assert "move_15" not in m and "move_60" in m and "move_240" in m


def test_summary_edge_ratio_and_random_benchmark_is_about_one():
    rng = np.random.default_rng(1)
    closes = 2000 + np.cumsum(rng.normal(0, 1, 6000))
    df = path(closes)
    df["session"] = "london"
    ends = np.minimum(np.arange(len(df)) + 30, len(df))
    idx, d = random_signals(df, df["time_utc"].iloc[0], df["time_utc"].iloc[-1], ends, size=3000)
    s = summarize(measure(df, idx, d, 15, ends)).set_index("horizon")
    assert s.loc["60", "edge_ratio"] == pytest.approx(1.0, abs=0.08)       # random walk: no edge
    assert abs(s.loc["60", "avg_move_atr"]) < 0.1
    assert s.loc["60", "ci_low"] < s.loc["60", "avg_move_atr"] < s.loc["60", "ci_high"]


def test_breakdowns_and_percentiles_use_all_signals():
    df = path([100, 102, 104, 106, 108, 110, 112] * 3)
    sig = pd.DataFrame({"body_atr": [0.9, 1.1, 1.5], "level_group": ["round", "structure", "both"],
                        "session": ["london"] * 3, "direction": ["bullish"] * 3, "h4_aligned": [True, False, True]})
    m = measure(df, np.array([0, 1, 2]), np.ones(3), 15, np.full(len(df), 10))
    b = breakdowns(sig, m, ["60"])
    assert set(b["body"]["body"]) == {"0.8-1.0", "1.0-1.2", "1.2+"}
    pct = excursion_percentiles(m)
    assert list(pct["percentile"]) == ["50%", "60%", "70%", "80%", "90%"]
