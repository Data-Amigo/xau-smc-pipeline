"""MSS with displacement, FVGs, H4 bias and premium/discount, and chart images.

The two end-to-end tests rebuild the Master Spec worked examples candle by candle and check the
engine lands on exactly the spec's levels (MSS, FVG and the A2/B limit price at the FVG midpoint).
"""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from conftest import aggregate
from xau.charts import pick_for_review, plot_setup
from xau.engine.bias import attach_h4_context, h4_context
from xau.engine.fvg import find_fvgs
from xau.engine.indicators import atr, previous_value
from xau.engine.liquidity import build_pools
from xau.engine.scan import scan
from xau.engine.structure import confirm_setups
from xau.engine.sweeps import resolve_pools
from xau.engine.swings import find_swings
from xau.settings import SessionWindow


def candles(rows, start="2024-01-15 00:00", minutes=15):
    """rows = [(low, close) or (low, close, high)]; high defaults to low + 6. Open = previous close."""
    t = pd.date_range(start, periods=len(rows), freq=f"{minutes}min", tz="UTC")
    lows = [r[0] for r in rows]
    closes = [r[1] for r in rows]
    highs = [r[2] if len(r) > 2 else r[0] + 6 for r in rows]
    opens = [closes[0]] + closes[:-1]
    return pd.DataFrame({"time_utc": t, "open": opens, "high": highs, "low": lows, "close": closes})


def setups_for(df, minutes=15, n=2):
    a = atr(df, 14)
    prev = previous_value(a)
    swings = find_swings(df, n, minutes)
    pools = build_pools(df, swings, a.to_numpy(), tolerance_atr=0.1, lookback_bars=96,
                        asian_window=SessionWindow(tz="UTC", start=time(0), end=time(6)), timeframe_minutes=minutes)
    sweeps, _ = resolve_pools(df, pools, prev, sweep_min_atr=0.1, sweep_max_atr=1.5, timeframe_minutes=minutes)
    fvgs = find_fvgs(df, prev, 0.1)
    setups = confirm_setups(df, sweeps, swings, fvgs, prev, window=8, displacement_body_atr=1.2,
                            timeframe_minutes=minutes)
    return sweeps, setups


# Master Spec Strategy A (M15, ATR about $6): swing low 3,560.00, last swing high 3,569.50.
SPEC_A_PREFIX = (
    [(3570, 3572)] * 16
    + [(3566, 3568), (3563, 3564), (3560.00, 3562), (3561, 3564), (3562, 3566)]
    + [(3563, 3565, 3569.50)]              # the last M15 swing high before the sweep: 3,569.50
    + [(3561.5, 3563)]
)
SWEEP_A = [(3557.80, 3561.20, 3563.90)]    # wick to 3,557.80, closes back above; its high is FVG candle 1


def swing_low_setup(sweeps, setups):
    sid = sweeps.index[(sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)][0]
    return setups[setups["sweep_id"] == sid].iloc[0]


def test_spec_example_a_mss_displacement_and_fvg():
    rows = SPEC_A_PREFIX + SWEEP_A + [
        (3561.0, 3569.00, 3569.40),        # displacement: body 7.80 (about 1.3 x ATR), still below 3,569.50
        (3566.70, 3571.80, 3572.40),       # MSS: first close above 3,569.50; its low is FVG candle 3
        (3569.5, 3572.0), (3570.0, 3573.0),
    ]
    df = candles(rows)
    sweeps, setups = setups_for(df)
    s = swing_low_setup(sweeps, setups)
    assert s["status"] == "confirmed"
    assert s["mss_level"] == 3569.50 and s["mss_close"] == 3571.80          # A1 entry
    assert s["mss_idx"] == len(SPEC_A_PREFIX) + 2 and s["disp_idx"] == len(SPEC_A_PREFIX) + 1
    assert s["disp_body_atr"] >= 1.2
    assert (s["fvg_low"], s["fvg_high"]) == (3563.90, 3566.70)
    assert s["fvg_mid"] == pytest.approx(3565.30)                            # A2 entry


def test_new_low_before_the_mss_invalidates():
    rows = SPEC_A_PREFIX + SWEEP_A + [(3557.50, 3560.5, 3563.0), (3562.0, 3571.0, 3572.0)] + [(3569, 3571)] * 3
    sweeps, setups = setups_for(candles(rows))
    assert swing_low_setup(sweeps, setups)["status"] == "invalidated"


def test_mss_without_a_strong_candle_is_no_displacement():
    drift = [(3561, 3563.5), (3562.5, 3565.5), (3564.5, 3567.5), (3566.5, 3569.0), (3568, 3570.5)]
    sweeps, setups = setups_for(candles(SPEC_A_PREFIX + SWEEP_A + drift + [(3569, 3571)] * 3))
    s = swing_low_setup(sweeps, setups)
    assert s["status"] == "no_displacement" and s["disp_body_atr"] < 1.2


def test_no_close_above_within_8_candles_is_no_mss_and_short_data_is_pending():
    chop = [(3559.0, 3562.0), (3560.0, 3564.0)] * 5
    sweeps, setups = setups_for(candles(SPEC_A_PREFIX + SWEEP_A + chop))
    assert swing_low_setup(sweeps, setups)["status"] == "no_mss"
    sweeps, setups = setups_for(candles(SPEC_A_PREFIX + SWEEP_A + chop[:3]))
    assert swing_low_setup(sweeps, setups)["status"] == "pending"


# Master Spec Strategy B (M5, ATR about $3): London sweep of the Asian low, MSS above 3,601.20.
def spec_b_frame():
    rows = []
    for i in range(72):                                         # 00:00-05:55 UTC: Asian window
        rows.append((3596.80 if i == 50 else 3600.0, 3601.5, 3612.40 if i == 20 else 3603.0))
    for i in range(18):                                         # 06:00-07:25: quiet; swing high 3,601.20 at 07:00
        rows.append((3598.2, 3599.5, 3601.20 if i == 12 else 3601.0))
    rows += [
        (3594.90, 3597.60, 3598.0),     # 07:30 UTC = 10:30 EAT: sweep of the Asian low 3,596.80
        (3596.5, 3597.0, 3598.2),
        (3596.6, 3597.4, 3598.3),
        (3596.9, 3597.6, 3598.40),      # 07:45: FVG candle 1 (high 3,598.40)
        (3597.3, 3601.70, 3602.0),      # 07:50 = 10:50 EAT: MSS, body 4.10, closes above 3,601.20
        (3600.10, 3601.5, 3602.3),      # 07:55: FVG candle 3 (low 3,600.10)
        (3600.5, 3602.0, 3602.8), (3601.0, 3602.5, 3603.0),
    ]
    return candles(rows, start="2024-01-15 00:00", minutes=5)


def test_spec_example_b_london_mss_and_fvg_midpoint(cfg):
    res = scan(spec_b_frame(), "M5", cfg)
    s = res.setups[res.setups["sweep_kind"] == "asian_low"].iloc[0]
    assert s["status"] == "confirmed" and s["direction"] == "bullish"
    assert s["mss_level"] == 3601.20 and s["mss_close"] == 3601.70
    assert s["mss_time_eat"].strftime("%H:%M") == "10:50" and s["mss_session"] == "london"
    assert s["disp_body_atr"] == pytest.approx(4.10 / res.bars["atr"].iloc[int(s["disp_idx"]) - 1])
    assert (s["fvg_low"], s["fvg_high"]) == (3598.40, 3600.10)
    assert s["fvg_mid"] == pytest.approx(3599.25)                            # Strategy B entry
    assert s["fvg_count"] == 1


# ---------------------------------------------------------------- FVG unit
def test_fvg_bullish_bearish_and_minimum_size():
    df = candles([(100, 101, 102), (101, 106, 107), (103, 105, 108), (99, 100, 104), (95, 96, 98), (93, 94, 95)],
                 minutes=60)
    f = find_fvgs(df, np.full(len(df), 5.0), 0.1)
    bull = f[f["direction"] == "bullish"].iloc[0]
    assert (bull["low"], bull["high"], bull["known_idx"]) == (102, 103, 2)   # candle 3 low 103 > candle 1 high 102
    bear = f[f["direction"] == "bearish"]
    assert ((bear["low"] == 98) & (bear["high"] == 103)).any()               # candle 3 high 98 < candle 1 low 103
    assert ((bear["low"] == 95) & (bear["high"] == 99)).any()                # candle 3 high 95 < candle 1 low 99
    assert find_fvgs(df, np.full(len(df), 50.0), 0.1).query("direction == 'bullish'").empty   # 1 < 0.1 x 50


# ---------------------------------------------------------------- H4 bias and premium/discount
def h4_bars(closes_hl):
    t = pd.date_range("2024-01-08 00:00", periods=len(closes_hl), freq="4h", tz="UTC")
    c, h, lo = zip(*closes_hl, strict=True)
    return pd.DataFrame({"time_utc": t, "open": c, "high": h, "low": lo, "close": c})


def test_h4_bias_flips_on_closes_beyond_swings_and_tracks_the_range():
    seq = [(100, 101, 99), (102, 103, 101), (104, 110, 103), (103, 104, 102), (101, 102, 100), (100, 101, 99),
           (99, 100, 95), (101, 102, 100), (103, 104, 102), (106, 107, 105), (111, 112, 110),
           (108, 109, 107), (104, 105, 103), (94, 96, 93)]
    ctx = h4_context(h4_bars(seq), n=2)
    assert ctx["h4_bias"].iloc[:10].isna().all()                  # no break yet
    assert ctx["h4_bias"].iloc[10] == "up"                        # close 111 > swing high 110
    assert ctx["h4_bias"].iloc[13] == "down"                      # close 94 < swing low 95
    assert ctx["h4_range_high"].iloc[9] == 110 and ctx["h4_range_low"].iloc[9] == 95
    assert ctx["h4_equilibrium"].iloc[9] == 102.5


def test_lower_timeframe_sees_only_closed_h4_candles():
    seq = [(100, 101, 99), (102, 103, 101), (104, 110, 103), (103, 104, 102), (101, 102, 100), (100, 101, 99),
           (99, 100, 95), (101, 102, 100), (103, 104, 102), (106, 107, 105), (111, 112, 110), (112, 113, 111)]
    h4 = h4_bars(seq)
    ctx = h4_context(h4, n=2)
    m15 = pd.DataFrame({"time_utc": pd.to_datetime(["2024-01-09 16:00", "2024-01-09 19:45", "2024-01-09 20:00"],
                                                   utc=True)})
    out = attach_h4_context(m15, ctx)
    # the H4 candle 16:00-20:00 closes above 110 at 20:00: only the 20:00 M15 candle may know it
    assert pd.isna(out["h4_bias"].iloc[0]) and pd.isna(out["h4_bias"].iloc[1])
    assert out["h4_bias"].iloc[2] == "up"


# ---------------------------------------------------------------- no look-ahead, end to end
def test_setups_never_change_when_future_candles_are_added(cfg, m5_frame):
    h4 = aggregate(m5_frame, "H4")
    full = scan(m5_frame, "M5", cfg, h4=h4)
    cols = ["sweep_idx", "status", "mss_level", "mss_idx", "disp_idx", "fvg_low", "fvg_high", "h4_bias",
            "h4_location"]
    for cut in (2000, 6500, 11000):
        cutoff = m5_frame["time_utc"].iloc[cut - 1] + pd.Timedelta(minutes=5)
        part = scan(m5_frame.iloc[:cut], "M5", cfg, h4=h4[h4["time_utc"] + pd.Timedelta(hours=4) <= cutoff])
        final_full = full.setups[full.setups["final_idx"] <= cut - 1][cols].reset_index(drop=True)
        final_part = part.setups[part.setups["final_idx"] <= cut - 1][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(final_full, final_part, check_dtype=False)


# ---------------------------------------------------------------- charts
def test_chart_image_is_written(cfg, tmp_path):
    res = scan(spec_b_frame(), "M5", cfg)
    row = res.setups[res.setups["sweep_kind"] == "asian_low"].iloc[0]
    out = plot_setup(res.bars, row, tmp_path / "b.png", "M5")
    assert out.exists() and out.stat().st_size > 10_000
    assert len(pick_for_review(res.setups, 1)) == 1


# ---------------------------------------------------------------- dealing range follows the trend (2026-12-06 fix)
def test_after_a_bullish_break_the_range_runs_from_the_protected_low_to_the_new_high():
    seq = [(100, 101, 99), (102, 103, 101), (104, 110, 103), (103, 104, 102), (101, 102, 100), (100, 101, 99),
           (99, 100, 95), (101, 102, 100), (103, 104, 102), (106, 107, 105), (111, 112, 110),
           (115, 118, 114), (113, 114, 112)]
    ctx = h4_context(h4_bars(seq), n=2)
    assert ctx["h4_bias"].iloc[10] == "up"
    # old way: fixed 95-110 range, so 113 would read premium against a stale 102.5 line
    assert ctx["h4_range_low"].iloc[12] == 95 and ctx["h4_range_high"].iloc[12] == 118
    assert ctx["h4_equilibrium"].iloc[12] == pytest.approx(106.5)


# ---------------------------------------------------------------- invalidation buffer
def test_small_poke_past_the_wick_cancels_only_with_the_strict_rule():
    rows = SPEC_A_PREFIX + SWEEP_A + [(3557.30, 3561.2, 3563.0), (3561.0, 3569.0, 3569.4),
                                      (3566.70, 3571.80, 3572.4), (3569.5, 3572.0), (3570, 3573)]
    df = candles(rows)
    a = atr(df, 14)
    prev = previous_value(a)
    swings = find_swings(df, 2, 15)
    pools = build_pools(df, swings, a.to_numpy(), tolerance_atr=0.1, lookback_bars=96,
                        asian_window=SessionWindow(tz="UTC", start=time(0), end=time(6)), timeframe_minutes=15)
    sweeps, _ = resolve_pools(df, pools, prev, sweep_min_atr=0.1, sweep_max_atr=1.5, timeframe_minutes=15)
    fvgs = find_fvgs(df, prev, 0.1)
    sid = sweeps.index[(sweeps["kind"] == "swing_low") & (sweeps["level"] == 3560.0)][0]
    for buffer, expected in ((0.0, "invalidated"), (0.2, "confirmed")):   # poke 0.50 < 0.2 x ATR (about 1.2)
        st = confirm_setups(df, sweeps, swings, fvgs, prev, window=8, displacement_body_atr=1.2,
                            timeframe_minutes=15, invalidation_buffer_atr=buffer)
        assert st[st["sweep_id"] == sid].iloc[0]["status"] == expected


# ---------------------------------------------------------------- strategy candidate filters
def _setup(**kw):
    base = dict(status="confirmed", direction="bullish", sweep_kind="swing_low", sweep_session="london",
                mss_session="london", h4_bias="up", h4_location="discount", fvg_mid=3565.3,
                sweep_time_utc=pd.Timestamp("2024-03-04 08:00", tz="UTC"))
    base.update(kw)
    return base


def test_strategy_filters_follow_the_spec_and_the_relaxations():
    from xau.strategy.candidates import SPEC_RULES, Rules, candidates, monthly_counts
    s = pd.DataFrame([
        _setup(),                                                  # 0 A1, A2
        _setup(h4_location="premium"),                             # 1 A only if location relaxed
        _setup(fvg_mid=np.nan),                                    # 2 A1 yes, A2 no
        _setup(sweep_session="asian_range"),                       # 3 A only if sweep may be earlier
        _setup(h4_bias="down"),                                    # 4 never A (bias against)
        _setup(sweep_kind="asian_low"),                            # 5 B1, B2
        _setup(sweep_kind="pdh", direction="bearish", h4_bias="up"),  # 6 B2 only (bias against)
        _setup(status="invalidated"),                              # 7 nothing
    ])
    ids = lambda v, r=SPEC_RULES: list(candidates(s, v, r).index)  # noqa: E731
    assert ids("A1") == [0, 2] and ids("A2") == [0]
    assert ids("A1", Rules(require_location=False)) == [0, 1, 2]
    assert ids("A1", Rules(sweep_in_killzone=False)) == [0, 2, 3]
    assert ids("B1") == [5] and ids("B2") == [5, 6]
    per = monthly_counts(candidates(s, "A1"), pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-04-30", tz="UTC"))
    assert list(per) == [0, 0, 2, 0]
