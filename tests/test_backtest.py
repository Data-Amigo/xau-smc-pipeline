"""Backtest mechanics: the Master Spec worked trades, fills, exits, risk limits, sizing modes, holdout lock."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from xau.backtest.account import run_account
from xau.backtest.runner import HoldoutLocked, period_bounds, run_backtest
from xau.backtest.simulate import Market, run_position, simulate_variant
from xau.data.ingest import pull_timeframe
from xau.db.models import BacktestRun, Signal
from xau.db.session import session_scope
from xau.settings import Costs


def spec_cfg(cfg, spread=0.30, slip=0.0):
    """Spec examples use a $0.30 spread, no slippage, ATR $6."""
    return cfg.model_copy(update={"costs": Costs(spread_usd=spread, slippage_usd=slip)})


def market(rows, start="2024-01-15 10:00", minutes=15, atr=6.0, spread=0.30):
    """rows = [(open, high, low, close)]."""
    t = pd.date_range(start, periods=len(rows), freq=f"{minutes}min", tz="UTC")
    o, h, lo, c = (np.array(x, dtype=float) for x in zip(*rows, strict=True))
    days = t.tz_convert(None).normalize().to_numpy().astype("datetime64[D]").astype(np.int64)
    return Market(times=pd.Series(t), o=o, h=h, lo=lo, c=c, spread=np.full(len(rows), spread),
                  atr=np.full(len(rows), atr), day=days)


def cand(**kw):
    base = dict(direction="bullish", sweep_extreme=3557.80, mss_idx=5, mss_close=3571.80, fvg_mid=3565.30,
                fvg_known_idx=5, fvg_low=3563.90, fvg_high=3566.70, sweep_level=3560.0, mss_level=3569.50,
                sweep_kind="swing_low", h4_location="discount", h4_bias="up",
                sweep_time_utc=pd.Timestamp("2024-01-15 10:30", tz="UTC"))
    base.update(kw)
    return base


FLAT = (3570.0, 3572.0, 3568.0, 3571.0)


# ---------------------------------------------------------------- Master Spec worked trades
def test_spec_a1_trade_entry_stop_target_and_2r(cfg):
    rows = [FLAT] * 6 + [(3571.50, 3575.0, 3570.0, 3574.0), (3574.0, 3590.0, 3573.0, 3589.0),
                         (3589.0, 3603.0, 3588.0, 3600.0), FLAT]
    tr = simulate_variant(market(rows), pd.DataFrame([cand()]), "A1", spec_cfg(cfg), cfg.strategies["A1"])
    t = tr.iloc[0]
    assert t["status"] == "taken"
    assert t["entry"] == pytest.approx(3571.80)          # next open 3,571.50 + spread 0.30
    assert t["stop"] == pytest.approx(3556.30)           # 3,557.80 - 0.2 x 6 - 0.30
    assert t["risk"] == pytest.approx(15.50) and t["target"] == pytest.approx(3602.80)
    assert t["exit_reason"] == "target" and t["outcome_r"] == pytest.approx(2.0)


def test_spec_a2_limit_fills_at_fvg_midpoint(cfg):
    rows = [FLAT] * 6 + [(3570.0, 3571.0, 3566.0, 3567.0), (3567.0, 3568.0, 3564.8, 3566.0),
                         (3566.0, 3575.0, 3565.5, 3574.0), (3574.0, 3584.0, 3573.0, 3583.0), FLAT]
    tr = simulate_variant(market(rows), pd.DataFrame([cand()]), "A2", spec_cfg(cfg), cfg.strategies["A2"])
    t = tr.iloc[0]
    assert t["status"] == "taken" and t["entry_idx"] == 7  # ask low 3,564.80 + 0.30 reaches 3,565.30
    assert t["entry"] == pytest.approx(3565.30) and t["risk"] == pytest.approx(9.0)
    assert t["target"] == pytest.approx(3583.30)
    assert t["exit_reason"] == "target" and t["outcome_r"] == pytest.approx(2.0)


@pytest.mark.parametrize("bar,reason", [
    ((3570.0, 3585.0, 3569.0, 3584.0), "target_before_fill"),
    ((3550.0, 3552.0, 3548.0, 3551.0), "gap_through_stop"),
])
def test_a2_cancelled_when_price_leaves_before_filling(cfg, bar, reason):
    rows = [FLAT] * 6 + [bar] + [FLAT] * 3
    tr = simulate_variant(market(rows), pd.DataFrame([cand()]), "A2", spec_cfg(cfg), cfg.strategies["A2"])
    assert tr.iloc[0]["status"] == "cancelled" and tr.iloc[0]["reason"] == reason


def test_a2_candle_through_the_limit_to_the_stop_fills_then_loses_1r(cfg):
    rows = [FLAT] * 6 + [(3570.0, 3571.0, 3556.0, 3560.0)] + [FLAT] * 3
    tr = simulate_variant(market(rows), pd.DataFrame([cand()]), "A2", spec_cfg(cfg), cfg.strategies["A2"])
    t = tr.iloc[0]
    assert t["status"] == "taken" and t["exit_reason"] == "stop" and t["outcome_r"] == pytest.approx(-1.0)


def test_a2_expires_after_six_candles(cfg):
    tr = simulate_variant(market([FLAT] * 15), pd.DataFrame([cand()]), "A2", spec_cfg(cfg), cfg.strategies["A2"])
    assert tr.iloc[0]["reason"] == "expired"


# ---------------------------------------------------------------- exits
def test_stop_counts_first_when_both_are_hit_in_one_candle():
    m = market([FLAT, (3571.0, 3610.0, 3550.0, 3580.0)])
    ex = run_position(m, True, 1, 3571.0, 3556.0, 3601.0, slippage=0.0)
    assert ex.reason == "stop" and ex.price == 3556.0


def test_gap_through_the_stop_exits_at_the_open_with_slippage():
    m = market([FLAT, FLAT, (3540.0, 3545.0, 3538.0, 3542.0)])
    ex = run_position(m, True, 1, 3571.0, 3556.0, 3601.0, slippage=0.10)
    assert ex.reason == "stop" and ex.price == pytest.approx(3539.90)   # worse than -1R: a real gap


def test_short_stops_trigger_on_the_ask():
    m = market([FLAT, (3571.0, 3584.80, 3570.0, 3572.0)], spread=0.30)
    ex = run_position(m, False, 1, 3571.0, 3585.0, 3543.0, slippage=0.0)
    assert ex.reason == "stop"                      # bid high 3,584.80 + 0.30 spread reaches 3,585.00


# ---------------------------------------------------------------- risk limits
def test_one_trade_at_a_time_and_daily_loss_limit(cfg):
    loss = (3570.0, 3571.0, 3550.0, 3552.0)
    rows = [FLAT] * 6 + [(3571.5, 3572.0, 3570.0, 3571.0), loss] + [FLAT] * 3 + [(3571.5, 3572, 3570, 3571), loss] \
        + [FLAT] * 4
    c1, c2 = cand(mss_idx=5), cand(mss_idx=6)
    c3 = cand(mss_idx=10)
    c4 = cand(mss_idx=14)                                                   # same day, after two losses
    tr = simulate_variant(market(rows), pd.DataFrame([c1, c2, c3, c4]), "A1", spec_cfg(cfg), cfg.strategies["A1"])
    assert list(tr["status"]) == ["taken", "skipped", "taken", "skipped"]
    assert tr.iloc[1]["reason"] == "position_open"
    assert tr.iloc[3]["reason"] in ("daily_loss_limit", "max_trades_per_day")


# ---------------------------------------------------------------- dollars on $50 (Master Spec sizing table)
def test_sizing_modes_on_the_50_dollar_account(cfg):
    trades = pd.DataFrame([{"status": "taken", "exit_idx": 1, "exit_time": pd.Timestamp("2024-01-15", tz="UTC"),
                            "risk": 15.50, "outcome_r": -1.0}])
    strict = run_account(trades, cfg, "strict")[1]
    min_lot_sized, min_lot = run_account(trades, cfg, "min_lot")
    micro_sized, micro = run_account(trades, cfg, "micro")
    assert strict["trades_sized"] == 0 and strict["end_balance"] == 50.0           # 0.0003 lots: skipped
    assert min_lot_sized.iloc[0]["risk_usd"] == pytest.approx(15.50)               # 31% of the account
    assert min_lot["end_balance"] == pytest.approx(34.50)
    assert micro_sized.iloc[0]["lots"] == pytest.approx(0.03)
    assert micro_sized.iloc[0]["risk_usd"] == pytest.approx(0.465)                 # spec: risks $0.47


# ---------------------------------------------------------------- holdout lock and full run
def test_holdout_stays_locked_until_opened(cfg):
    with pytest.raises(HoldoutLocked):
        period_bounds(cfg, "holdout", open_holdout=False)
    start, end = period_bounds(cfg, "holdout", open_holdout=True)
    assert start == pd.Timestamp("2025-01-01", tz="UTC")


def test_run_backtest_end_to_end_and_stored(cfg, engine, fake_mt5):
    for tf in ("M15", "H4"):
        pull_timeframe(fake_mt5, engine, "XAUUSDm", tf, date(2024, 1, 1),
                       end=pd.Timestamp("2024-03-01", tz="UTC").to_pydatetime())
    res = run_backtest(cfg, engine, ["A1", "A2"], "build", baseline_runs=20)
    assert [v.variant for v in res.variants] == ["A1", "A2"]
    for v in res.variants:
        assert set(v.accounts) == {"strict", "min_lot", "micro"}
        assert v.run_id is not None
    with session_scope(engine) as s:
        assert s.query(BacktestRun).count() == 2
        assert s.query(Signal).count() == sum(int(v.trades["status"].isin(["taken", "cancelled"]).sum())
                                              for v in res.variants)
