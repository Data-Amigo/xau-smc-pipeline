"""Late-evening drift test (G1), defined before it was run (2026-12-09).

Evidence: the anatomy study found the "late" session (after New York's 17:00 close and the daily
break, to the end of the trading day at 00:00 UTC = 03:00 EAT) drifting up, +0.015 daily ATR a day
in 2021-2024. That was the only session whose interval excluded 0.

G1 rule, one version only:
* buy at the open of the first candle after the daily break (the market reopens around New York
  18:00, which is 01:00 EAT in UK/US summer and 02:00 EAT in winter);
* sell at the close of the trading day's last candle (just before 03:00 EAT);
* every trading day that has a late session (none on Fridays: the market closes for the weekend).
The position opens after the daily rollover and closes before the next one, so no swap is charged.

Costs: candles are bid prices, so a buy pays the spread recorded on the entry candle (the median
spread where the record is 0) plus slippage on entry and on exit. The exit is a sell at the bid.

Pass rule (agreed before the run): the average net result must be above 0 with its 95% interval
above 0 on 2021-2024. Only then is the holdout opened, once, for this exact rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.research.anatomy import session_of


def late_trades(bars: pd.DataFrame, daily_atr_prev: pd.Series, point: float, slippage_usd: float,
                entry_delay_bars: int = 0) -> pd.DataFrame:
    """One G1 trade per trading day with a late session. `entry_delay_bars` > 0 enters that many
    candles after the reopen instead (for learning only: how much the reopen spread costs)."""
    from xau.engine.sessions import trading_day

    b = bars.reset_index(drop=True)
    raw = b["spread_points"].to_numpy(dtype=float) * point if "spread_points" in b else np.zeros(len(b))
    fallback = float(np.median(raw[raw > 0])) if (raw > 0).any() else 0.0
    spread = np.where(raw > 0, raw, fallback)
    day = trading_day(b["time_utc"])
    late = session_of(b["time_utc"]) == "late"
    ny_hour = b["time_utc"].dt.tz_convert("America/New_York").dt.hour.to_numpy()
    rows = []
    for d, idx in pd.Series(np.arange(len(b)))[late].groupby(day[late].to_numpy()):
        idx = idx.to_numpy()
        idx = idx[ny_hour[idx] >= 18]                       # after the daily break only
        if len(idx) < 2 + entry_delay_bars:
            continue
        e, x = idx[entry_delay_bars], idx[-1]
        datr = daily_atr_prev.get(pd.Timestamp(d), np.nan)
        gross = b.at[x, "close"] - b.at[e, "open"]
        cost = spread[e] + 2 * slippage_usd
        rows.append({"trading_day": pd.Timestamp(d), "entry_time": b.at[e, "time_utc"],
                     "exit_time": b.at[x, "time_utc"] + (b.at[x, "time_utc"] - b.at[x - 1, "time_utc"]),
                     "entry_bid": b.at[e, "open"], "exit_bid": b.at[x, "close"], "spread_usd": spread[e],
                     "spread_recorded": raw[e] > 0, "gross_usd": gross, "cost_usd": cost, "net_usd": gross - cost,
                     "datr": datr})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["gross_atr"] = t["gross_usd"] / t["datr"]
        t["net_atr"] = t["net_usd"] / t["datr"]
        t["year"] = t["trading_day"].dt.year
        t["weekday"] = t["trading_day"].dt.day_name().str[:3]
    return t


def summarize_trades(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"n": 0}
    net = t["net_usd"]
    half = 1.96 * net.std(ddof=1) / np.sqrt(len(net)) if len(net) > 1 else np.nan
    return {"n": len(t), "gross_usd": t["gross_usd"].mean(), "cost_usd": t["cost_usd"].mean(),
            "net_usd": net.mean(), "ci_low": net.mean() - half, "ci_high": net.mean() + half,
            "pct_net_positive": (net > 0).mean(), "pct_gross_positive": (t["gross_usd"] > 0).mean(),
            "total_net_usd_per_oz": net.sum(), "gross_atr": t["gross_atr"].mean(), "net_atr": t["net_atr"].mean(),
            "median_spread_usd": t["spread_usd"].median(), "hold_minutes": ((t["exit_time"] - t["entry_time"])
                                                                           .dt.total_seconds() / 60).median()}
