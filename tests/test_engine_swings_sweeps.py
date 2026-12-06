"""Swings, liquidity pools and sweeps, including the Master Spec worked examples and a look-ahead test."""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from xau.engine.indicators import atr, previous_value
from xau.engine.liquidity import build_pools, equal_level_pools
from xau.engine.scan import scan
from xau.engine.sweeps import resolve_pools
from xau.engine.swings import find_swings
from xau.settings import SessionWindow


def candles(rows, start="2024-01-15 00:00", minutes=15):
    """rows = [(low, close) or (low, close, high)]; high defaults to low + 6 (true range 6 = ATR 6)."""
    t = pd.date_range(start, periods=len(rows), freq=f"{minutes}min", tz="UTC")
    lows = [r[0] for r in rows]
    closes = [r[1] for r in rows]
    highs = [r[2] if len(r) > 2 else r[0] + 6 for r in rows]
    opens = [closes[0]] + closes[:-1]
    return pd.DataFrame({"time_utc": t, "open": opens, "high": highs, "low": lows, "close": closes})


# A falling market that prints a swing low at 3,560.00 (Master Spec Strategy A, M15, ATR $6).
# Every candle has a true range of exactly 6, so the ATR ruler is exactly $6.
SPEC_A_PREFIX = (
    [(3570, 3572)] * 16                    # warm-up: ATR(14) settles at 6.0
    + [(3566, 3568), (3563, 3564)]         # two lower lows on the left
    + [(3560.00, 3562)]                    # the swing low: 3,560.00
    + [(3561, 3564), (3562, 3566)]         # two higher lows on the right: swing confirmed here
    + [(3563, 3565), (3561.5, 3563)]       # drift back down towards the level
)
SWING_ROW = 18


def run(df, n=2, minutes=15):
    swings = find_swings(df, n, minutes)
    a = atr(df, 14)

    pools = build_pools(df, swings, a.to_numpy(), tolerance_atr=0.1, lookback_bars=96,
                        asian_window=SessionWindow(tz="UTC", start=time(0), end=time(6)), timeframe_minutes=minutes)
    sweeps, resolved = resolve_pools(df, pools, previous_value(a), sweep_min_atr=0.1, sweep_max_atr=1.5,
                                     timeframe_minutes=minutes)
    return swings, resolved, sweeps


def swing_low_pool(resolved):
    return resolved[(resolved["kind"] == "swing_low") & (resolved["level"] == 3560.0)].iloc[0]


# ---------------------------------------------------------------- swings
def test_swing_low_found_and_known_only_after_n_candles():
    df = candles(SPEC_A_PREFIX)
    sw = find_swings(df, 2, 15)
    low = sw[(sw["side"] == "low") & (sw["price"] == 3560.0)].iloc[0]
    assert low["idx"] == SWING_ROW and low["confirm_idx"] == SWING_ROW + 2
    assert low["known_at"] == df["time_utc"].iloc[SWING_ROW + 2] + pd.Timedelta(minutes=15)


def test_flat_double_top_counts_once_and_last_candles_are_never_swings():
    df = candles([(98, 100, 101), (100, 102, 103), (101, 103, 106), (101, 104, 106), (100, 101, 104),
                  (99, 100, 103), (98, 99, 102)], minutes=60)
    highs = find_swings(df, 2, 60).query("side == 'high'")
    assert list(highs["idx"]) == [2]                          # the second 106 is not a new swing
    tail = find_swings(df.iloc[:4], 2, 60)
    assert tail.empty or tail["confirm_idx"].max() < 4        # a swing needs N candles after it


# ---------------------------------------------------------------- Master Spec, Strategy A: sweep of 3,560.00
def test_spec_example_a_wick_to_3557_80_closing_back_inside_is_a_sweep():
    df = candles(SPEC_A_PREFIX + [(3557.80, 3561.20, 3563.0)])   # wick to 3,557.80, close back above 3,560
    _, resolved, sweeps = run(df)
    sw = sweeps[(sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)].iloc[0]
    assert sw["direction"] == "bullish" and sw["extreme"] == 3557.80 and sw["close"] == 3561.20
    assert sw["atr_ref"] == pytest.approx(6.0)
    assert sw["depth"] == pytest.approx(2.20) and sw["depth_atr"] == pytest.approx(2.20 / 6)
    assert sw["known_at"] == df["time_utc"].iloc[-1] + pd.Timedelta(minutes=15)
    assert swing_low_pool(resolved)["outcome"] == "swept"


@pytest.mark.parametrize("wick_low,close,expected", [
    (3559.50, 3561.0, "open"),      # 0.50 = 0.08 x ATR: too shallow, decides nothing, pool stays live
    (3559.40, 3561.0, "swept"),     # 0.60 = exactly 0.1 x ATR: inside the band (edges inclusive)
    (3551.00, 3561.0, "swept"),     # 9.00 = exactly 1.5 x ATR
    (3550.90, 3561.0, "overrun"),   # 9.10 > 1.5 x ATR: went too far, no sweep
    (3557.80, 3559.0, "broken"),    # closed below the level: a breakout, not a sweep
])
def test_sweep_band_and_outcomes(wick_low, close, expected):
    df = candles(SPEC_A_PREFIX + [(wick_low, close, 3563.0)])
    _, resolved, sweeps = run(df)
    assert swing_low_pool(resolved)["outcome"] == expected
    has_sweep = ((sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)).any()
    assert bool(has_sweep) is (expected == "swept")


def test_shallow_poke_then_real_sweep_later():
    df = candles(SPEC_A_PREFIX + [(3559.50, 3561.0, 3563.0), (3560.5, 3562.0), (3558.0, 3561.0, 3563.0)])
    _, resolved, sweeps = run(df)
    sw = sweeps[(sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)].iloc[0]
    assert sw["idx"] == len(df) - 1 and sw["extreme"] == 3558.0


def test_pool_expires_after_lookback():
    drift = [(3562, 3565)] * 100                                # 100 candles that never reach 3,560
    df = candles(SPEC_A_PREFIX + drift + [(3557.80, 3561.20, 3563.0)])
    _, resolved, sweeps = run(df)
    assert swing_low_pool(resolved)["outcome"] == "expired"
    assert not ((sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)).any()


# ---------------------------------------------------------------- equal lows
def test_equal_lows_pool_uses_the_lower_level():
    rows = (SPEC_A_PREFIX + [(3562, 3566), (3563, 3567), (3560.40, 3562), (3561, 3565), (3562, 3566)])
    df = candles(rows)
    sw = find_swings(df, 2, 15)
    eq = equal_level_pools(df, sw, atr(df, 14).to_numpy(), 0.1, 96)
    lows = eq[eq["kind"] == "equal_lows"]
    assert len(lows) == 1 and lows.iloc[0]["level"] == 3560.0   # 3,560.00 and 3,560.40 are within 0.6


# ---------------------------------------------------------------- Master Spec, Strategy B: Asian low sweep in London
def test_spec_example_b_london_sweep_of_asian_low(cfg):
    t0 = pd.Timestamp("2024-01-15 00:00", tz="UTC")             # Monday, UK/US winter time
    rows = []
    for i in range(72):                                         # 00:00-05:55 UTC Asian window on M5
        low = 3600.0
        high = 3603.0
        if i == 20:
            high = 3612.40
        if i == 50:
            low = 3596.80
        rows.append((low, 3601.5, high))
    rows += [(3600.0, 3601.5, 3603.0)] * 18                     # 06:00-07:25: quiet, above the low
    rows += [(3594.90, 3597.60, 3601.0)]                        # 07:30 UTC = 10:30 EAT: the sweep candle
    rows += [(3597.0, 3599.0, 3601.0)] * 3
    df = candles(rows, start=str(t0), minutes=5)
    res = scan(df, "M5", cfg)
    sw = res.sweeps[res.sweeps["kind"] == "asian_low"].iloc[0]
    assert sw["level"] == 3596.80 and sw["extreme"] == 3594.90 and sw["close"] == 3597.60
    assert sw["depth"] == pytest.approx(1.90)
    assert sw["session"] == "london" and sw["time_eat"].strftime("%H:%M") == "10:30"
    assert 0.1 <= sw["depth_atr"] <= 1.5
    hi = res.pools[res.pools["kind"] == "asian_high"].iloc[0]
    assert hi["level"] == 3612.40 and hi["outcome"] == "open"


# ---------------------------------------------------------------- no look-ahead
def test_results_never_change_when_future_candles_are_added(cfg, m5_frame):
    full = scan(m5_frame, "M5", cfg)
    for cut in (1500, 4321, 8000, 11000):
        part = scan(m5_frame.iloc[:cut], "M5", cfg)
        cutoff = m5_frame["time_utc"].iloc[cut - 1] + pd.Timedelta(minutes=5)
        cols = ["kind", "level", "idx", "extreme", "close", "depth", "atr_ref"]
        a = full.sweeps[full.sweeps["known_at"] <= cutoff][cols].reset_index(drop=True)
        b = part.sweeps[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        sa = full.swings[full.swings["known_at"] <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(sa, part.swings.reset_index(drop=True))
        assert np.allclose(full.bars["atr"].iloc[:cut], part.bars["atr"], equal_nan=True)


def test_scan_runs_on_every_timeframe(cfg, fake_mt5):
    for tf in ("H4", "H1", "M15", "M5"):
        res = scan(fake_mt5.frames[tf], tf, cfg)
        assert set(res.pools["outcome"]) <= {"swept", "broken", "overrun", "expired", "open"}
        assert (res.sweeps["depth_atr"].between(0.1 - 1e-9, 1.5 + 1e-9)).all()


def test_no_asian_range_on_h4_because_candles_overrun_the_window(cfg, fake_mt5):
    h4 = scan(fake_mt5.frames["H4"], "H4", cfg).pools
    m15 = scan(fake_mt5.frames["M15"], "M15", cfg).pools
    assert not h4["kind"].str.startswith("asian").any() and h4["kind"].eq("pdh").any()
    assert m15["kind"].str.startswith("asian").any()
