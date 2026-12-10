"""Market anatomy (the clock): session split, Nairobi-time slots and the CLI, on synthetic gold hours."""

import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO, aggregate, make_m5
from xau.research import anatomy as an
from xau.research.signals import daily_bars


def _prepared(start="2024-02-01", end="2024-04-06"):   # 14 days of daily ATR warm-up first
    m15 = aggregate(make_m5(start, end, seed=4), "M15")
    d = daily_bars(m15)
    return an.prepare(m15, pd.Series(d["atr"].shift(1).to_numpy(), index=d["time_utc"]))


def test_sessions_follow_each_market_clock():
    t = pd.Series(pd.to_datetime(["2024-03-05 06:30", "2024-03-05 07:00", "2024-03-05 12:45", "2024-03-05 13:00",
                                  "2024-04-02 06:00", "2024-04-02 12:00", "2024-04-02 21:00", "2024-03-03 23:00"],
                                 utc=True))
    # winter: London 07:00 = 07:00 UTC, NY 08:00 = 13:00 UTC; after both clock changes one hour earlier;
    # NY 17:00 = 21:00 UTC in April; Sunday 23:00 reopen counts as Asia
    assert list(an.session_of(t)) == ["asia", "london", "london", "new_york", "london", "new_york", "late", "asia"]


def test_slots_are_nairobi_time_and_never_mix_sunday_with_monday():
    b = _prepared()
    assert an.slot_order()[0] == "03:00" and an.slot_order()[-1] == "02:30"
    first = b.iloc[0]
    assert first["eat_slot"] == (first["time_utc"] + pd.Timedelta(hours=3)).floor("30min").strftime("%H:%M")
    s = an.slot_table(b)
    row = s[(s["season"] == "all year") & (s["eat_slot"] == "02:00")].iloc[0]
    others = s[(s["season"] == "all year") & (s["eat_slot"] != "02:00")]["range_atr"]
    assert row["range_atr"] < others.max() * 1.5          # not a whole-day range glued into one slot


def test_day_extremes_and_transitions_cover_the_days():
    b = _prepared()
    ext = an.day_extremes(b)
    assert set(ext["high_session"]) <= set(an.SESSION_ORDER) and len(ext) >= 20
    tr = an.transitions(b, __import__("xau.settings", fromlist=["SessionWindow"]).SessionWindow(
        tz="UTC", start=pd.Timestamp("00:00").time(), end=pd.Timestamp("06:00").time()))
    assert set(tr["london_took"]) <= {"high", "low", "both", "neither"}
    summ = an.transition_summary(tr)
    assert summ["london_to_ny"]["ny_same_direction"].between(0, 1).all()
    ev = an.clock_events(b)
    assert "US data 08:30" in set(ev["event"]) and (ev["spike_x"] > 0).all()


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_anatomy_runs_end_to_end(monkeypatch, tmp_path, fresh_env):
    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from xau import cli

    m15 = aggregate(make_m5("2021-07-20", "2021-12-01", seed=6, price=1800.0), "M15")
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", lambda e, s, tf, start=None, end=None:
                        m15[(m15["time_utc"] >= start) & (m15["time_utc"] <= end)].reset_index(drop=True))
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    res = CliRunner().invoke(cli.app, ["anatomy"])
    assert res.exit_code == 0, res.output
    assert "Where the day's high and low are made" in res.output
    assert (tmp_path / "data_out" / "anatomy" / "clock_build.png").exists()
