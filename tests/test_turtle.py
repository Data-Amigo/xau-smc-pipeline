"""Strategy T (Turtle, gold): each rule checked on a hand-built price path with a known answer.

Flat days run 100-101 (true range 1), so N = 1 and with $10,000, 1% risk and 100 oz per lot a Unit
is exactly 1.00 lot. Spread and slippage are 0 unless a test says otherwise.
"""

import numpy as np
import pandas as pd
import pytest

from xau.strategy import turtle as tt

FLAT = (100.5, 101.0, 100.0, 100.5)


def build(days: list[list[tuple]], spread_points: float = 0.0) -> pd.DataFrame:
    """One list of hour candles (open, high, low, close) per weekday, from Mon 1 Jan 2024."""
    rows, d = [], pd.Timestamp("2024-01-01", tz="UTC")
    for bars in days:
        while d.day_of_week >= 5:
            d += pd.Timedelta(days=1)
        for k, (o, h, lo, c) in enumerate(bars):
            rows.append({"time_utc": d + pd.Timedelta(hours=k + 1), "open": o, "high": h, "low": lo, "close": c,
                         "spread_points": spread_points})
        d += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def params(system="S2", **kw):
    base = {"system": system, "slippage_usd": 0.0, "point": 0.001}
    base.update(kw)
    return tt.TurtleParams(**base)


def run(days, system="S2", start_day=56, spread_points=0.0, **kw):
    h1 = build(days, spread_points)
    dayz = tt.trading_day(h1["time_utc"]).drop_duplicates().reset_index(drop=True)
    return tt.run_turtle(h1, dayz.iloc[start_day], dayz.iloc[-1], params(system, **kw))


# ----------------------------------------------------------------------------- volatility and levels
def test_n_is_the_turtle_formula_seeded_with_a_20_day_average():
    h1 = build([[FLAT]] * 25 + [[(100.5, 103.5, 100.5, 103.0)]])
    from xau.research.signals import daily_bars
    d = daily_bars(h1)
    n = tt.turtle_n(d)
    assert np.isnan(n.iloc[18]) and n.iloc[19] == pytest.approx(1.0)
    # day 26: TR = max(3, |103.5-100.5|, |100.5-100.5|) = 3 -> N = (19 x 1 + 3) / 20
    assert n.iloc[25] == pytest.approx((19 * 1 + 3) / 20)


def test_channels_use_completed_days_only():
    h1 = build([[FLAT]] * 60 + [[(100.5, 105.0, 100.0, 104.0)]])
    from xau.research.signals import daily_bars
    lv = tt.daily_levels(daily_bars(h1))
    assert lv["hi55"].iloc[-1] == 101.0              # today's 105 is not in today's channel
    assert lv["n_prev"].iloc[-1] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- entries
def test_s2_long_enters_one_tick_above_the_55_day_high():
    days = [[FLAT]] * 60 + [[(100.5, 100.8, 100.4, 100.7), (100.7, 101.4, 100.6, 101.3)]] + [[FLAT]] * 3
    t = run(days)["trades"]
    first = t.iloc[0]
    assert first["direction"] == "long" and first["entry_price"] == pytest.approx(101.001)
    assert first["unit_lots"] == pytest.approx(1.0) and first["n_at_entry"] == pytest.approx(1.0)


def test_gap_through_the_level_fills_at_the_open():
    days = [[FLAT]] * 60 + [[(103.0, 103.4, 102.8, 103.2)]] + [[(103.2, 103.3, 103.0, 103.1)]]
    t = run(days)["trades"]
    assert t.iloc[0]["entry_price"] == pytest.approx(103.0)


def test_buys_pay_the_spread_and_slippage():
    days = [[FLAT]] * 60 + [[(100.5, 100.8, 100.4, 100.7), (100.7, 101.4, 100.6, 101.3)]] + [[FLAT]] * 3
    t = run(days, spread_points=200, slippage_usd=0.1)["trades"]      # spread 0.2
    assert t.iloc[0]["entry_price"] == pytest.approx(101.001 + 0.1)   # the ask crossed 101 -> 101.001 + slippage


def test_short_is_the_mirror():
    days = [[FLAT]] * 60 + [[(100.5, 100.6, 99.5, 99.6)]] + [[(99.6, 99.7, 99.4, 99.5)]] * 2
    t = run(days)["trades"]
    s = t.iloc[0]
    assert s["direction"] == "short" and s["entry_price"] == pytest.approx(99.999)


# ----------------------------------------------------------------------------- adding units and stops
def _rally_then_fall():
    up = [[(100.7, 101.4, 100.6, 101.3)],                    # entry 101.001
          [(101.3, 101.6, 101.2, 101.55)],                   # add at 101.501
          [(101.55, 102.1, 101.5, 102.0)],                   # add at 102.001
          [(102.0, 102.6, 101.95, 102.5)],                   # add at 102.501 (4th Unit)
          [(102.5, 103.2, 102.45, 103.1)]]                   # no 5th Unit
    fall = [[(103.1, 103.1, 100.3, 100.4)]]                   # through the stop 102.501 - 2 = 100.501
    return [[FLAT]] * 60 + up + fall + [[FLAT]] * 2


def test_units_added_every_half_n_up_to_four_and_stop_follows_the_latest():
    t = run(_rally_then_fall())["trades"]
    first = t.iloc[0]
    assert first["units"] == 4
    assert first["exit_reason"] == "stop" and first["exit_price"] == pytest.approx(100.501)
    fills = [101.001, 101.501, 102.001, 102.501]
    assert first["gross_usd"] == pytest.approx(sum((100.501 - f) * 1.0 * 100 for f in fills))


def test_exit_channel_closes_before_a_lower_stop():
    # entry 101.001, stop 99.001; the 20-day low of the flat days is 100 -> exits at 100 first
    days = [[FLAT]] * 60 + [[(100.7, 101.4, 100.6, 101.3)], [(101.3, 101.35, 99.8, 99.9)]] + [[FLAT]] * 2
    t = run(days)["trades"]
    assert t.iloc[0]["exit_reason"] == "exit_channel" and t.iloc[0]["exit_price"] == pytest.approx(100.0)


def test_r_is_measured_on_the_first_units_2n_risk():
    t = run(_rally_then_fall())["trades"].iloc[0]
    assert t["risk_usd"] == pytest.approx(2 * 1.0 * 1.0 * 100)
    assert t["net_r"] == pytest.approx(t["net_usd"] / 200)


# ----------------------------------------------------------------------------- System 1 skip rule and failsafe
def _trend(start, days, step=0.7):
    out, x = [], start
    for _ in range(days):
        out.append([(x, x + 1.0, x, x + 0.9)])
        x += step
    return out, x


def test_s1_skips_the_breakout_after_a_winner_and_takes_the_55_day_failsafe():
    trend, top = _trend(100.7, 14)                               # breakout, then a steady rise
    drop = [[(top, top, top - 3.0, top - 2.9)]]                   # through the 10-day low -> shadow exits in profit
    base = top - 2.9
    flat2 = [[(base, base + 0.5, base - 0.5, base)]] * 25          # new 20-day range under the old highs
    hi55 = top + 1.0
    second = [[(base, base + 0.7, base - 0.1, base + 0.6)]]        # new 20-day breakout -> skipped
    to55 = [[(base + 0.6, hi55 + 0.5, base + 0.5, hi55 + 0.4)]]     # through the 55-day high -> failsafe
    days = [[FLAT]] * 60 + trend + drop + flat2 + second + to55 + [[FLAT]]
    res = run(days, system="S1")
    shadow, skipped, t = res["shadow"], res["skipped"], res["trades"]
    assert bool(shadow.iloc[0]["winner"]) is True
    assert (skipped["reason"] == "previous 20-day breakout was a winner").any()
    assert "failsafe" in set(t["kind"])
    assert t.iloc[0]["kind"] == "S1"


def test_s1_takes_the_next_breakout_after_a_loser():
    first = [[(100.7, 101.4, 100.6, 101.3)], [(101.3, 101.3, 98.5, 98.6)]]   # breakout, then a 2N loss
    calm = [[(99.5, 100.0, 99.0, 99.5)]] * 25
    second = [[(99.5, 100.6, 99.4, 100.5)]]                                     # new 20-day high (> 100)
    res = run([[FLAT]] * 60 + first + calm + second + [[FLAT]], system="S1")
    assert bool(res["shadow"].iloc[0]["winner"]) is False
    kinds = list(res["trades"]["kind"])
    assert kinds[:2] == ["S1", "S1"]


# ----------------------------------------------------------------------------- sizing, drawdown rule, swap
def test_sizing_equity_and_the_drawdown_rule():
    assert tt.sizing_equity(12_000, 10_000) == 12_000
    assert tt.sizing_equity(9_500, 10_000) == 10_000          # less than a full 10% down: no cut
    assert tt.sizing_equity(8_900, 10_000) == pytest.approx(8_000)
    assert tt.sizing_equity(7_900, 10_000) == pytest.approx(6_400)


def test_unit_below_the_minimum_lot_is_not_traded():
    days = [[FLAT]] * 60 + [[(100.5, 100.8, 100.4, 100.7), (100.7, 101.4, 100.6, 101.3)]] + [[FLAT]] * 2
    res = run(days, start_equity=50.0)                                   # 1% of $50 / (1 x 100) = 0.005 lot
    assert res["trades"].empty and (res["skipped"]["reason"] == "Unit below the minimum lot").any()


def test_swap_nights_and_charge():
    ny = lambda s: pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")  # noqa: E731
    assert tt.nights_between(ny("2024-03-04 10:00"), ny("2024-03-07 10:00")) == 5     # Mon, Tue, Wed x3
    days = [[FLAT]] * 60 + [[(100.7, 101.4, 100.6, 101.3)], [(101.3, 101.35, 99.8, 99.9)]] + [[FLAT]] * 2
    t = run(days, swap_long_points=-45)["trades"].iloc[0]
    nights = tt.nights_between(t["entry_time"], t["exit_time"])
    assert t["swap_usd"] == pytest.approx(nights * -45 * 0.001 * 100 * 1.0)
    assert t["net_usd"] == pytest.approx(t["gross_usd"] + t["swap_usd"])


def test_report_numbers_add_up():
    res = run(_rally_then_fall())
    r = tt.report(res)
    assert r["trades"] == len(res["trades"])
    assert r["total_net_usd"] == pytest.approx(res["trades"]["net_usd"].sum())
    assert r["yearly"].sum() == pytest.approx(res["equity"].iloc[-1] - 10_000)


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_turtle_runs_both_systems_and_writes_check_charts(monkeypatch, tmp_path, fresh_env):
    from typer.testing import CliRunner

    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from conftest import REPO, aggregate, make_m5
    from xau import cli

    h1 = aggregate(make_m5("2021-03-01", "2022-03-01", seed=12, price=1800.0), "H1")
    h1["spread_points"] = 200
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", lambda e, s, tf, start=None, end=None:
                        h1[(h1["time_utc"] >= start) & (h1["time_utc"] <= end)].reset_index(drop=True))
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    res = CliRunner().invoke(cli.app, ["turtle", "--swap-long-points", "-45", "--check", "2"])
    assert res.exit_code == 0, res.output
    assert "Swap short NOT set" in res.output and "pass rule:" in res.output
    out = tmp_path / "data_out" / "turtle"
    assert (out / "report_build.txt").exists() and (out / "trades_S2_build.csv").exists()
    assert len(list(out.glob("check_S*_build_*.png"))) >= 2
