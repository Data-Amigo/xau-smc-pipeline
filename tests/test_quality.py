import pandas as pd

from conftest import aggregate, make_m5
from xau.data.quality import check_cross_timeframe, classify_gaps, infer_point, run_checks


def by_name(report):
    return {c.name: c for c in report.checks}


def test_clean_data_passes_every_critical_check(cfg, m5_frame):
    h1 = aggregate(m5_frame, "H1")
    rep = run_checks(h1, "XAUUSDm", "H1", cfg.quality, m5=m5_frame)
    assert rep.passed, [c for c in rep.checks if not c.passed]
    assert by_name(rep)["timezone"].passed
    assert by_name(rep)["cross_timeframe"].details["mismatches"] == 0


def test_point_is_inferred_from_prices(m5_frame):
    assert infer_point(m5_frame) == 0.001


def test_gaps_are_classified(cfg, m5_frame):
    gaps = classify_gaps(m5_frame, "M5", cfg.quality.daily_break_max_minutes)
    kinds = set(gaps["kind"])
    assert kinds <= {"weekend", "daily_break"}
    assert (gaps["kind"] == "weekend").sum() >= 8


def test_duplicate_bar_fails(cfg, m5_frame):
    df = pd.concat([m5_frame, m5_frame.iloc[[100]]])
    assert not by_name(run_checks(df, "XAUUSDm", "M5", cfg.quality))["duplicates"].passed


def test_broken_candle_fails(cfg, m5_frame):
    df = m5_frame.copy()
    df.loc[50, "high"] = df.loc[50, "low"] - 1
    rep = run_checks(df, "XAUUSDm", "M5", cfg.quality)
    assert not rep.passed and not by_name(rep)["ohlc_integrity"].passed


def test_missing_trading_day_is_a_critical_gap(cfg, m5_frame):
    day = m5_frame["time_utc"].dt.floor("D") == pd.Timestamp("2024-01-17", tz="UTC")  # a Wednesday
    rep = run_checks(m5_frame[~day], "XAUUSDm", "M5", cfg.quality)
    gaps = by_name(rep)["gaps"]
    assert not gaps.passed and gaps.severity == "critical"


def test_wrong_server_offset_is_caught(cfg, m5_frame):
    shifted = m5_frame.copy()
    shifted["time_utc"] = shifted["time_utc"] + pd.Timedelta(hours=2)   # as if the offset were set 2h wrong
    tz = by_name(run_checks(shifted, "XAUUSDm", "M5", cfg.quality))["timezone"]
    assert not tz.passed and tz.details["suggested_offset_change_hours"] is not None


def test_spike_is_flagged(cfg, m5_frame):
    df = m5_frame.copy()
    df.loc[500, "high"] = df.loc[500, "high"] + 80
    spikes = by_name(run_checks(df, "XAUUSDm", "M5", cfg.quality))["spikes"]
    assert not spikes.passed and spikes.severity == "warning"


def test_zero_spread_is_flagged(cfg, m5_frame):
    df = m5_frame.copy()
    df.loc[10, "spread_points"] = 0
    assert not by_name(run_checks(df, "XAUUSDm", "M5", cfg.quality))["spread_sanity"].passed


def test_cross_timeframe_mismatch_is_caught(cfg):
    m5 = make_m5("2024-01-01", "2024-01-15", seed=3)
    h1 = aggregate(m5, "H1")
    h1.loc[h1.index[:40], "close"] += 1.0          # 40 of ~230 hours disagree
    res = check_cross_timeframe(m5, h1, 0.001, cfg.quality)
    assert not res.passed and res.details["mismatches"] == 40


def test_empty_timeframe_fails(cfg):
    rep = run_checks(pd.DataFrame(columns=["time_utc", "open", "high", "low", "close", "spread_points"]),
                     "XAUUSDm", "H4", cfg.quality)
    assert not rep.passed


def test_report_is_json_safe(cfg, m5_frame):
    import json

    rep = run_checks(aggregate(m5_frame, "H1"), "XAUUSDm", "H1", cfg.quality, m5=m5_frame)
    json.dumps(rep.to_dict())          # raises if any numpy/pandas value slipped through
