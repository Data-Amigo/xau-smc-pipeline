"""Part 2a: trend strength, efficiency ratio, structure flips, Newey-West intervals, and the CLI."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO, aggregate, make_m5
from xau.engine.indicators import atr
from xau.research import regimes as rg


def test_trend_strength_and_buckets():
    up = pd.Series(100 * np.exp(np.cumsum(np.full(40, 0.01) + np.random.default_rng(1).normal(0, 0.002, 40))))
    s = rg.trend_strength(up)
    assert s.iloc[-1] > 2 and rg.strength_bucket(s).iloc[-1] == "strong"
    flat = pd.Series(100 + np.tile([0.0, 1.0], 20))
    assert rg.efficiency_ratio(flat).iloc[-1] < 0.1                      # back and forth = sideways
    assert rg.efficiency_ratio(pd.Series(np.arange(40.0))).iloc[-1] == pytest.approx(1.0)
    assert list(rg.strength_bucket(pd.Series([0.5, -1.5, 2.5]))) == ["weak", "moderate", "strong"]


def test_hac_interval_widens_for_overlapping_windows():
    rng = np.random.default_rng(3)
    iid = rng.normal(0, 1, 4000)
    m, lo, hi, n = rg.hac_ci(iid, 0)
    assert n == 4000 and lo < 0 < hi and (hi - lo) == pytest.approx(2 * 1.96 / np.sqrt(4000), rel=0.1)
    overlapping = pd.Series(iid).rolling(10).sum().dropna()               # 10-step windows share 9 steps
    _, lo0, hi0, _ = rg.hac_ci(overlapping, 0)
    _, lo9, hi9, _ = rg.hac_ci(overlapping, 9)
    assert (hi9 - lo9) > 2 * (hi0 - lo0)                                  # naive interval far too narrow


def test_labels_flips_and_forward_moves():
    h4 = aggregate(make_m5("2024-01-01", "2024-05-01", seed=2), "H4")
    h4["atr"] = atr(h4, 14)
    b = rg.label(h4, "H4")
    assert set(b["structure"].dropna()) <= {"up", "down"}
    flips = b[b["flip"]]
    assert len(flips) > 0
    prev = b["structure"].ffill().shift(1)
    assert (flips["structure"] != prev[flips.index]).all()
    i = 100
    assert b.at[i, "fwd_1d"] == pytest.approx((b.at[i + 6, "close"] - b.at[i, "close"]) / b.at[i, "atr"])
    assert b["fwd_5d"].iloc[-30:].isna().all()                            # never reads past the data end
    p = rg.persistence(b.dropna(subset=["atr"]), "H4")
    assert {"strong uptrend", "plain long (any candle)"} <= set(p["group"])


@pytest.fixture
def fresh_env():
    from xau import settings
    settings.get_env.cache_clear()
    yield
    settings.get_env.cache_clear()


def test_cli_regimes_runs_end_to_end(monkeypatch, tmp_path, fresh_env):
    import xau.data.ingest as ingest
    import xau.db.session as dbs
    from xau import cli

    m5 = make_m5("2021-01-04", "2022-03-01", seed=5, price=1800.0)
    frames = {tf: aggregate(m5, tf) for tf in ("H1", "H4")}
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("XAU_CONFIG_PATH", str(REPO / "config" / "strategy_config.yaml"))
    monkeypatch.setattr(ingest, "load_bars", lambda e, s, tf, start=None, end=None:
                        frames[tf][(frames[tf]["time_utc"] >= start) & (frames[tf]["time_utc"] <= end)]
                        .reset_index(drop=True))
    monkeypatch.setattr(dbs, "get_engine", lambda: None)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    res = CliRunner().invoke(cli.app, ["regimes"])
    assert res.exit_code == 0, res.output
    for section in ("1. Landscape", "2. Persistence", "3. Alignment", "4. Ranges", "5. Structure shifts"):
        assert section in res.output
    assert (tmp_path / "data_out" / "regimes" / "persistence_build.png").exists()
    report = (tmp_path / "data_out" / "regimes" / "report_build.txt").read_text(encoding="utf-8")
    assert "5. Structure shifts" in report and "·" in report and "\x1b[" not in report
