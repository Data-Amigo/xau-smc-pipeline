"""G1 late-evening drift: entry after the daily break, exit before the day ends, real spread charged."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO, aggregate, make_m5
from xau.research.late_drift import late_trades, summarize_trades
from xau.research.signals import daily_bars


def _m15(start="2024-02-01", end="2024-04-06"):
    m15 = aggregate(make_m5(start, end, seed=8), "M15")
    m15["spread_points"] = 200
    return m15


def test_trades_enter_after_the_break_and_exit_before_the_day_ends():
    m15 = _m15()
    d = daily_bars(m15)
    t = late_trades(m15, pd.Series(d["atr"].shift(1).to_numpy(), index=d["time_utc"]), 0.001, 0.10)
    assert len(t) > 20
    ny = t["entry_time"].dt.tz_convert("America/New_York")
    assert (ny.dt.hour >= 18).all()                                            # after the daily break
    assert (t["exit_time"] <= t["trading_day"] + pd.Timedelta(days=1)).all()    # out by 00:00 UTC
    assert set(t["weekday"]) <= {"Mon", "Tue", "Wed", "Thu"}                   # no late session on Friday
    assert np.allclose(t["cost_usd"], 0.2 + 0.2)                               # 200 pts x 0.001 + 2 x slippage
    assert np.allclose(t["net_usd"], t["gross_usd"] - t["cost_usd"])
    s = summarize_trades(t)
    assert s["n"] == len(t) and s["ci_low"] <= s["net_usd"] <= s["ci_high"]


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_late_study_runs(monkeypatch, tmp_path, fresh_env):
    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from xau import cli

    m15 = _m15("2021-07-20", "2021-12-01")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", lambda e, s, tf, start=None, end=None:
                        m15[(m15["time_utc"] >= start) & (m15["time_utc"] <= end)].reset_index(drop=True))
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    res = CliRunner().invoke(cli.app, ["study", "--signal", "late"])
    assert res.exit_code == 0, res.output
    assert "verdict:" in res.output and "by year" in res.output
    assert (tmp_path / "data_out" / "study" / "trades_G1_build.csv").exists()
    assert "verdict:" in (tmp_path / "data_out" / "study" / "report_late_build.txt").read_text(encoding="utf-8")
