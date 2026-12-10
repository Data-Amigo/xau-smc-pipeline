"""G2 H4 trend filter: entries/exits on structure turns, swap nights, equity, buy-and-hold, CLI."""

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO, aggregate, make_m5
from xau.engine.indicators import atr
from xau.research import regimes as rg
from xau.research import trend_filter as tf


def _ts(s):
    return pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")


def test_swap_nights_count_rollovers_with_triple_wednesday():
    assert tf.swap_nights(_ts("2024-03-04 10:00"), _ts("2024-03-07 10:00")) == 5   # Mon, Tue, Wed x3
    assert tf.swap_nights(_ts("2024-03-08 10:00"), _ts("2024-03-11 10:00")) == 1   # Friday only, weekend free
    assert tf.swap_nights(_ts("2024-03-04 18:00"), _ts("2024-03-05 16:00")) == 0   # opened after, closed before


def test_a_candle_closing_at_new_year_counts_in_the_old_year():
    idx = pd.DatetimeIndex(["2024-12-31 20:00", "2025-01-01 00:00"], tz="UTC")
    y = tf.yearly(pd.Series([10.0, 12.0], index=idx))
    assert list(y.index) == [2024] and y.iloc[0] == 12.0


def _labelled():
    h4 = aggregate(make_m5("2023-06-01", "2024-03-01", seed=9), "H4")
    h4["spread_points"] = 200
    h4["atr"] = atr(h4, 14)
    return rg.label(h4, "H4").dropna(subset=["atr"]).reset_index(drop=True)


def test_trades_follow_structure_turns_and_equity_adds_up():
    b = _labelled()
    costs = tf.Costs(point=0.001, slippage_usd=0.10, swap_long_points=-40)
    t = tf.g2_trades(b, costs)
    assert len(t) > 3
    up = b["structure"] == "up"
    for r in t.itertuples():
        assert up.iloc[r.entry_idx - 1] and not up.iloc[r.entry_idx - 2]       # bought the candle after the turn
        if r.exit_reason == "trend_down":
            assert not up.iloc[r.exit_idx - 1]                                 # sold the candle after it ended
        assert r.entry_fill == pytest.approx(b.at[r.entry_idx, "open"] + 0.2 + 0.1)
    assert (t["swap_usd"] <= 0).all() and (t["swap_usd"] == t["swap_nights"] * -0.04).all()
    eq = tf.equity_curve(b, t, costs)
    assert eq.iloc[-1] == pytest.approx(t["net_usd"].sum())
    assert tf.yearly(eq).sum() == pytest.approx(eq.iloc[-1])
    bh = tf.buy_and_hold(b, costs)
    assert len(bh) == 1 and bh["exit_reason"].iloc[0] == "period_end"
    s = tf.summary(t, eq, b)
    assert 0 < s["time_in_market"] < 1 and s["max_drawdown_usd"] >= 0


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_g2_runs(monkeypatch, tmp_path, fresh_env):
    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from xau import cli

    h4 = aggregate(make_m5("2021-03-01", "2022-03-01", seed=11, price=1800.0), "H4")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", lambda e, s, t, start=None, end=None:
                        h4[(h4["time_utc"] >= start) & (h4["time_utc"] <= end)].reset_index(drop=True))
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    res = CliRunner().invoke(cli.app, ["study", "--signal", "g2", "--swap-long-points", "-40"])
    assert res.exit_code == 0, res.output
    assert "verdict:" in res.output and "buy and hold" in res.output
    assert (tmp_path / "data_out" / "study" / "equity_G2_build.png").exists()
    assert (tmp_path / "data_out" / "study" / "report_g2_build.txt").exists()
