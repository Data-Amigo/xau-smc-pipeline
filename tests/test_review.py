"""Trade review charts: grouping and a chart that renders from a trade row."""

import pandas as pd

from conftest import aggregate, make_m5
from xau.charts import pick_trades, plot_trade, trade_group


def make_trade(bars, sweep=100, entry=104, exit_=130, win=True):
    t = bars["time_utc"]
    lo = bars["low"].iloc[sweep]
    e = bars["open"].iloc[entry]
    risk = e - (lo - 0.5)
    return pd.Series({
        "variant": "A1", "direction": "long", "status": "taken", "sweep_time_utc": t.iloc[sweep],
        "sweep_kind": "swing_low", "sweep_level": lo + 0.4, "sweep_extreme": lo, "mss_level": e - 0.5,
        "fvg_low": e - 1.5, "fvg_high": e - 0.8, "h4_location": "discount", "h4_bias": "up",
        "entry_time": t.iloc[entry], "entry": e, "stop": e - risk, "target": e + 2 * risk, "risk": risk,
        "risk_atr": 3.2, "exit_time": t.iloc[exit_], "exit": e + 2 * risk if win else e - risk,
        "exit_reason": "target" if win else "stop", "outcome_r": 2.0 if win else -1.0,
        "mfe_r": 2.3 if win else 1.2, "mae_r": -0.4 if win else -1.0,
    })


def test_groups():
    bars = aggregate(make_m5("2024-03-04", "2024-03-09"), "M15")
    win, near = make_trade(bars), make_trade(bars, win=False)
    quick = near.copy()
    quick["mfe_r"] = 0.1
    assert [trade_group(x) for x in (win, near, quick)] == ["win", "near_miss", "quick_loss"]
    picks = pick_trades(pd.DataFrame([win, near, quick]), 1)
    assert sorted(picks["group"]) == ["near_miss", "quick_loss", "win"]


def test_trade_chart_renders(tmp_path):
    bars = aggregate(make_m5("2024-03-04", "2024-03-09"), "M15")
    out = plot_trade(bars, make_trade(bars), tmp_path / "t.png", "M15")
    assert out.exists() and out.stat().st_size > 10_000
