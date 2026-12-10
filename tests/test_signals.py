"""Session-drift and trend signals: the right candles, on both sides of the clock change."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO, aggregate, make_m5
from xau.engine.indicators import atr
from xau.research import signals as sg
from xau.research.signal_study import measure_bars, random_bars, summarize
from xau.settings import load_strategy_config


@pytest.fixture(scope="module")
def cfg():
    return load_strategy_config(REPO / "config" / "strategy_config.yaml")


@pytest.fixture(scope="module")
def h1():
    m5 = make_m5("2024-03-04", "2024-04-06", seed=3)        # spans the US (Mar 10) and UK (Mar 31) clock changes
    b = aggregate(m5, "H1")
    b["atr"] = atr(b, 14)
    return b


def test_asian_long_starts_at_midnight_utc_and_ends_at_six(h1, cfg):
    idx, d, ends = sg.asian_long(h1, cfg.sessions.asian_range)
    t = h1["time_utc"]
    assert (d == 1).all()
    assert ((t.iloc[idx] + pd.Timedelta(hours=1)).dt.hour == 0).all()     # candle closes at 00:00 UTC
    assert (t.iloc[ends[idx]].dt.hour == 6).all()                         # first candle at 06:00 UTC
    assert len(idx) >= 20                                                 # one per weekday


def test_west_short_follows_london_and_new_york_clocks(h1, cfg):
    idx, d, ends = sg.west_short(h1, cfg.sessions.london)
    t = h1["time_utc"]
    opens = (t.iloc[idx] + pd.Timedelta(hours=1)).dt.tz_convert("Europe/London")
    closes = (t.iloc[ends[idx] - 1] + pd.Timedelta(hours=1)).dt.tz_convert("America/New_York")   # last candle's close
    assert (d == -1).all()
    assert (opens.dt.hour == 7).all() and (closes.dt.hour == 17).all()
    utc_open = (t.iloc[idx] + pd.Timedelta(hours=1)).dt.hour
    assert set(utc_open) == {6, 7}                                        # 07:00 UTC in winter, 06:00 after Mar 31


def test_window_measure_runs_to_the_last_candle_before_the_end(h1, cfg):
    idx, d, ends = sg.asian_long(h1, cfg.sessions.asian_range)
    m = measure_bars(h1, idx[:3], d[:3], {"1": 1}, ends, "window_end")
    i = idx[0]
    expect = (h1["close"].iloc[i + 6] - h1["close"].iloc[i]) / h1["atr"].iloc[i]
    assert m["move_window_end"].iloc[0] == pytest.approx(expect)
    assert m["move_1"].iloc[0] == pytest.approx((h1["close"].iloc[i + 1] - h1["close"].iloc[i]) / h1["atr"].iloc[i])


def test_daily_bars_put_sunday_evening_into_monday(h1):
    d = sg.daily_bars(h1)
    assert (d["time_utc"].dt.day_of_week < 5).all()
    mon = d[d["time_utc"] == pd.Timestamp("2024-03-11", tz="UTC")].iloc[0]
    src = h1[(h1["time_utc"] >= "2024-03-10 23:00") & (h1["time_utc"] < "2024-03-12")]
    assert mon["open"] == src["open"].iloc[0] and mon["high"] == src["high"].max()


def test_donchian_fires_only_on_the_first_close_beyond_the_channel():
    c = np.array([10, 11, 10, 11, 10, 12, 13, 14, 11, 10, 9, 8], dtype=float)
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c})
    idx, d = sg.donchian_signals(bars, 3)
    # 12 > max(11, 10, 11) fires long; 13 and 14 are follow-ons; 11 < min(12, 13, 14) fires short; 10, 9, 8 follow
    assert list(idx) == [5, 8] and list(d) == [1.0, -1.0]


def test_fixed_side_benchmark_captures_drift():
    t = pd.date_range("2024-01-01", periods=4000, freq="h", tz="UTC")
    c = 2000 + 0.05 * np.arange(4000) + np.random.default_rng(2).normal(0, 1, 4000).cumsum() * 0.2
    bars = pd.DataFrame({"time_utc": t, "open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "atr": 2.0})
    ridx, rdir = random_bars(bars, t[0], t[-1], size=2000, direction=1.0)
    assert (rdir == 1).all()
    s = summarize(measure_bars(bars, ridx, rdir, {"6": 6})).set_index("horizon")
    assert s.loc["6", "avg_move_atr"] == pytest.approx(0.15, abs=0.05)   # 6 h x 0.05 / ATR 2


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_session_and_trend_studies_run_end_to_end(monkeypatch, tmp_path, fresh_env):
    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from xau import cli

    m5 = make_m5("2021-08-02", "2022-03-01", seed=5, price=1800.0)
    frames = {tf: aggregate(m5, tf) for tf in ("H1", "H4")}

    def fake_load(engine, symbol, tf, start=None, end=None):
        b = frames[tf]
        return b[(b["time_utc"] >= start) & (b["time_utc"] <= end)].reset_index(drop=True)

    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", fake_load)
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    runner = CliRunner()
    for kind in ("asian", "trend"):
        res = runner.invoke(cli.app, ["study", "--signal", kind])
        assert res.exit_code == 0, res.output
    out = res.output
    assert "F20D" in out and "F55D" in out and "F20H4" in out
    assert (tmp_path / "data_out" / "study" / "study_E1_build.png").exists()
    assert (tmp_path / "data_out" / "study" / "summary_F20H4_build.csv").exists()
