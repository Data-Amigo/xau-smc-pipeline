"""Strategy D: round-number levels, breakout detection, the breakout trade rules and the time exit."""

from datetime import date, time

import numpy as np
import pandas as pd
import pytest

from xau.backtest.breakout import simulate_breakouts
from xau.backtest.runner import run_backtest
from xau.backtest.simulate import Market, run_position
from xau.data.ingest import pull_timeframe
from xau.engine.breakouts import find_breakouts
from xau.engine.liquidity import round_number_pools
from xau.engine.sessions import window_end_index
from xau.settings import Costs, SessionWindow
from xau.strategy.candidates import breakout_candidates


def bars(rows, start="2024-01-15 08:00", minutes=15):
    """rows = [(open, high, low, close)]."""
    t = pd.date_range(start, periods=len(rows), freq=f"{minutes}min", tz="UTC")
    o, h, lo, c = zip(*rows, strict=True)
    return pd.DataFrame({"time_utc": t, "open": o, "high": h, "low": lo, "close": c})


def market(df, atr=4.0, spread=0.30):
    t = df["time_utc"].reset_index(drop=True)
    days = t.dt.tz_convert(None).dt.normalize().to_numpy().astype("datetime64[D]").astype(np.int64)
    return Market(times=t, o=df["open"].to_numpy(float), h=df["high"].to_numpy(float), lo=df["low"].to_numpy(float),
                  c=df["close"].to_numpy(float), spread=np.full(len(df), spread), atr=np.full(len(df), atr), day=days)


# ---------------------------------------------------------------- round numbers
def test_round_level_is_live_after_price_stays_clear_then_decided_by_the_touch():
    quiet = [(2005.0, 2007.0, 2003.0, 2006.0)] * 10            # clear of 2,010 and 2,000 for 10 candles
    df = bars(quiet + [(2006.0, 2013.0, 2005.0, 2012.0)])      # crosses 2,010
    pools = round_number_pools(df, 10.0, 8, 15)
    above = pools[(pools["level"] == 2010.0)].iloc[0]
    assert above["kind"] == "round_high" and above["active_idx"] == 8 and above["expire_idx"] == 11


def test_a_level_price_keeps_chopping_through_is_not_live():
    chop = [(2009.0, 2011.0, 2008.0, 2010.5), (2010.5, 2011.5, 2009.0, 2009.5)] * 6
    pools = round_number_pools(bars(chop), 10.0, 8, 15)
    assert pools[pools["level"] == 2010.0].empty


# ---------------------------------------------------------------- breakout detection
def resolved_pool(level, side, decided_idx, kind="swing_high"):
    return {"pool_id": 0, "kind": kind, "side": side, "level": level, "outcome": "broken", "decided_idx": decided_idx}


def test_breakout_needs_a_crossing_close_and_uses_the_nearest_level():
    df = bars([(2000, 2001, 1999, 2000.5), (2000.5, 2009, 2000, 2008.0), (2008, 2009, 2007, 2008.5)])
    df["session"] = "london"
    pools = pd.DataFrame([resolved_pool(2004.0, "high", 1), resolved_pool(2006.0, "high", 1, "round_high")])
    b = find_breakouts(df, pools, np.full(len(df), 4.0))
    row = b.iloc[0]
    assert len(b) == 1 and row["direction"] == "bullish"
    assert row["level"] == 2006.0 and row["level_kinds"] == "round_high+swing_high" and row["level_group"] == "both"
    assert row["body_atr"] == pytest.approx(7.5 / 4) and row["beyond_atr"] == pytest.approx(0.5)


def test_a_gap_open_beyond_the_level_is_not_a_breakout():
    df = bars([(2000, 2001, 1999, 2000.5), (2007, 2009, 2006.5, 2008.0)])      # previous close was below
    df["session"] = "london"
    gap_from_above = bars([(2008, 2009, 2007, 2008.5), (2008.5, 2010, 2008, 2009.0)])
    gap_from_above["session"] = "london"
    ok = find_breakouts(df, pd.DataFrame([resolved_pool(2004.0, "high", 1)]), np.full(2, 4.0))
    no = find_breakouts(gap_from_above, pd.DataFrame([resolved_pool(2004.0, "high", 1)]), np.full(2, 4.0))
    assert len(ok) == 1 and no.empty                           # already above the level: nothing crossed


def test_body_threshold_session_and_chase_filters():
    b = pd.DataFrame({"session": ["london", "london", "asian_range", "new_york"], "body_atr": [0.9, 0.7, 1.5, 1.3],
                      "beyond_atr": [0.4, 0.2, 0.3, 1.4]})
    assert list(breakout_candidates(b, {"break_body_atr": 0.8, "max_entry_beyond_atr": 1.0}).index) == [0]


# ---------------------------------------------------------------- trade rules
def d_cfg(cfg):
    return cfg.model_copy(update={"costs": Costs(spread_usd=0.30, slippage_usd=0.0)})


def cand(idx, level, direction="bullish"):
    return {"idx": idx, "direction": direction, "level": level, "level_kinds": "swing_high", "level_group": "structure",
            "n_levels": 1, "body_atr": 1.2, "range_atr": 1.5, "beyond_atr": 0.5, "session": "london", "hour_utc": 8,
            "weekday": "Mon", "h4_bias": "up", "h4_location": "premium", "h4_aligned": True,
            "time_utc": pd.Timestamp("2024-01-15 08:15", tz="UTC")}


def test_long_breakout_entry_stop_target_and_recorded_fields(cfg):
    df = bars([(2000, 2001, 1999, 2000.5), (2000.5, 2007, 2000, 2006.0), (2006.2, 2010, 2006, 2009),
               (2009, 2015, 2008.5, 2014.5), (2014.5, 2015, 2014, 2014.5)])
    m = market(df)
    tr = simulate_breakouts(m, pd.DataFrame([cand(1, 2004.0)]), "D1", d_cfg(cfg), cfg.strategies["D1"],
                            np.full(len(df), len(df)))
    t = tr.iloc[0]
    assert t["status"] == "taken"
    assert t["entry"] == pytest.approx(2006.50)                          # next open 2,006.20 + 0.30
    assert t["stop"] == pytest.approx(2004.0 - 0.8 - 0.3)                # level - 0.2 x ATR - spread
    assert t["risk"] == pytest.approx(3.6) and t["target"] == pytest.approx(2006.5 + 7.2)
    assert t["exit_reason"] == "target" and t["outcome_r"] == pytest.approx(2.0)
    assert t["entry_beyond_atr"] == pytest.approx(2.5 / 4) and not bool(t["retested"])
    assert t["cost_r"] == pytest.approx(0.30 / 3.6)


def test_stop_never_closer_than_half_an_atr_to_the_entry(cfg):
    df = bars([(2000, 2001, 1999, 2003.8), (2003.8, 2004.5, 2003.5, 2004.2), (2004.2, 2005, 2004, 2004.5)] + [
        (2004.5, 2005, 2004, 2004.5)] * 3)
    tr = simulate_breakouts(market(df), pd.DataFrame([cand(1, 2004.0)]), "D1", d_cfg(cfg), cfg.strategies["D1"],
                            np.full(len(df), len(df)))
    planned = 2004.2 + 0.3
    assert tr.iloc[0]["stop"] == pytest.approx(planned - 0.5 * 4.0)      # floor beats level - 1.1


def test_chasing_too_far_is_skipped(cfg):
    df = bars([(2000, 2001, 1999, 2000.5), (2000.5, 2010, 2000, 2009.0), (2009, 2010, 2008, 2009.5)])
    tr = simulate_breakouts(market(df), pd.DataFrame([cand(1, 2004.0)]), "D1", d_cfg(cfg), cfg.strategies["D1"],
                            np.full(len(df), len(df)))
    assert tr.iloc[0]["reason"] == "chased_too_far"                     # 5.3 past the level = 1.3 ATR


def test_time_exit_closes_at_market_at_the_session_end(cfg):
    df = bars([(2000, 2001, 1999, 2000.5), (2000.5, 2007, 2000, 2006.0)] + [(2006.2, 2007, 2005.5, 2006.5)] * 4)
    tr = simulate_breakouts(market(df), pd.DataFrame([cand(1, 2004.0)]), "D1", d_cfg(cfg), cfg.strategies["D1"],
                            np.full(len(df), 4))
    t = tr.iloc[0]
    assert t["exit_reason"] == "time" and t["exit_idx"] == 4 and t["exit"] == pytest.approx(2006.2)


def test_short_breakout_mirrors(cfg):
    df = bars([(2010, 2011, 2009, 2009.5), (2009.5, 2010, 2003, 2004.0), (2003.8, 2004, 2000, 2001),
               (2001, 2001.5, 1996, 1996.5), (1996.5, 1997, 1996, 1996.5)])
    tr = simulate_breakouts(market(df), pd.DataFrame([cand(1, 2006.0, "bearish")]), "D1", d_cfg(cfg),
                            cfg.strategies["D1"], np.full(len(df), len(df)))
    t = tr.iloc[0]
    assert t["direction"] == "short" and t["entry"] == pytest.approx(2003.8)
    assert t["stop"] == pytest.approx(2006.0 + 0.8 + 0.3) and t["exit_reason"] == "target"


def test_run_position_time_exit_and_session_end_index():
    m = market(bars([(2000, 2001, 1999, 2000.5)] * 6))
    ex = run_position(m, True, 1, 2000.5, 1990.0, 2020.0, 0.1, time_exit_idx=3)
    assert ex.reason == "time" and ex.idx == 3 and ex.price == pytest.approx(1999.9)
    t = pd.Series(pd.date_range("2024-01-15 11:00", periods=20, freq="15min", tz="UTC"))
    ny = SessionWindow(tz="America/New_York", start=time(7), end=time(10))   # winter: ends 15:00 UTC
    idx = window_end_index(t, ny)
    assert t.iloc[idx[0]] == pd.Timestamp("2024-01-15 15:00", tz="UTC")


def test_run_backtest_with_breakout_variants(cfg, engine, fake_mt5):
    for tf in ("M15", "H4"):
        pull_timeframe(fake_mt5, engine, "XAUUSDm", tf, date(2024, 1, 1),
                       end=pd.Timestamp("2024-03-01", tz="UTC").to_pydatetime())
    res = run_backtest(cfg, engine, ["D1", "D2", "D3"], "build", baseline_runs=10)
    counts = [v.metrics["trades"] for v in res.variants]
    assert counts[0] >= counts[1] >= counts[2]                 # a stricter body can only remove breakouts
    t = res.variants[0].trades
    assert {"level_kinds", "entry_beyond_atr", "cost_r", "retested", "h4_aligned"} <= set(t.columns)
