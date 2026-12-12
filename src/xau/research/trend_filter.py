"""G2: the H4 trend filter, long only (rules fixed 2026-12-10, before the first run).

Lead from part 2a: 5 days after an H4-uptrend candle gold rose +0.99 ATR vs +0.51 for any candle,
and about 0 during H4 downtrends. A trend filter's job is to keep most of the rise while staying out
of the bad stretches, so G2 is judged against simply buying and holding over the same period.

Rule:
* H4 structure = the existing bias rule (xau.engine.bias, swing_n 3), known at each H4 close.
* When it turns up (from down or from unknown), buy at the next H4 candle's open.
* Hold while it stays up; when it turns down, sell at the next H4 candle's open.
* Long only, one position, flat otherwise. A position still open at the period end is closed at the
  last close.

Costs (per 1 oz): buy at the ask = the entry candle's open + its recorded spread (median where it is
0) + $0.10 slippage; sell at the bid open - $0.10 slippage. Swap: charged at each daily rollover
(New York 17:00) the position is held through, Monday-Friday, three nights on Wednesday (the usual
convention covering the weekend; check your broker). Swap is given in points per night exactly as MT5
shows it (Specification -> Swap long, swap type "in points"; negative = you pay); 1 point = the
symbol's point size in USD per oz.

Buy-and-hold pays the same spread, slippage and swap.

Pass rule (agreed before the run): G2 makes money after all costs in at least 3 of the 4 calendar
years (2021 is Sep-Dec), AND its total profit divided by its maximum drawdown beats buy-and-hold's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Costs:
    point: float
    slippage_usd: float = 0.10
    swap_long_points: float = 0.0

    @property
    def swap_usd_per_night(self) -> float:
        return self.swap_long_points * self.point


def swap_nights(entry: pd.Timestamp, exit_: pd.Timestamp) -> int:
    """Rollovers (New York 17:00, Mon-Fri, Wednesday x3) between entry and exit."""
    ny_in, ny_out = entry.tz_convert("America/New_York"), exit_.tz_convert("America/New_York")
    nights = 0
    for d in pd.date_range(ny_in.normalize(), ny_out.normalize(), freq="D"):
        moment = d + pd.Timedelta(hours=17)
        if d.day_of_week < 5 and ny_in < moment <= ny_out:
            nights += 3 if d.day_of_week == 2 else 1
    return nights


def _spreads(b: pd.DataFrame, point: float) -> np.ndarray:
    raw = b["spread_points"].to_numpy(dtype=float) * point if "spread_points" in b else np.zeros(len(b))
    fallback = float(np.median(raw[raw > 0])) if (raw > 0).any() else 0.0
    return np.where(raw > 0, raw, fallback)


def _trade(b: pd.DataFrame, spread: np.ndarray, e: int, x: int | None, costs: Costs) -> dict:
    """Entry at open[e]; exit at open[x], or at the last close when x is None."""
    entry_t = b.at[e, "time_utc"]
    entry_fill = b.at[e, "open"] + spread[e] + costs.slippage_usd
    if x is None:
        last = len(b) - 1
        exit_t = b.at[last, "time_utc"] + (b.at[last, "time_utc"] - b.at[last - 1, "time_utc"])
        exit_fill, reason = b.at[last, "close"] - costs.slippage_usd, "period_end"
    else:
        exit_t, exit_fill, reason = b.at[x, "time_utc"], b.at[x, "open"] - costs.slippage_usd, "trend_down"
    nights = swap_nights(entry_t, exit_t)
    swap = nights * costs.swap_usd_per_night
    gross = (b.at[x, "open"] if x is not None else b.at[len(b) - 1, "close"]) - b.at[e, "open"]
    return {"entry_idx": e, "exit_idx": x if x is not None else len(b), "entry_time": entry_t, "exit_time": exit_t,
            "entry_fill": entry_fill, "exit_fill": exit_fill, "exit_reason": reason, "gross_usd": gross,
            "cost_usd": spread[e] + 2 * costs.slippage_usd, "swap_nights": nights, "swap_usd": swap,
            "net_usd": exit_fill - entry_fill + swap, "hold_days": (exit_t - entry_t).total_seconds() / 86400}


def g2_trades(b: pd.DataFrame, costs: Costs) -> pd.DataFrame:
    """`b`: H4 candles of the test period only, with a `structure` column (up / down / None)."""
    b = b.reset_index(drop=True)
    spread = _spreads(b, costs.point)
    up = (b["structure"] == "up").to_numpy()
    rows, entry = [], None
    for i in range(len(b) - 1):
        if entry is None and up[i] and (i == 0 or not up[i - 1]):
            if i == 0:
                continue                                  # already up when the period starts: wait for a fresh turn
            entry = i + 1
        elif entry is not None and not up[i] and i + 1 > entry:
            rows.append(_trade(b, spread, entry, i + 1, costs))
            entry = None
    if entry is not None and entry < len(b):
        rows.append(_trade(b, spread, entry, None, costs))
    return pd.DataFrame(rows)


def buy_and_hold(b: pd.DataFrame, costs: Costs) -> pd.DataFrame:
    b = b.reset_index(drop=True)
    return pd.DataFrame([_trade(b, _spreads(b, costs.point), 0, None, costs)])


def equity_curve(b: pd.DataFrame, trades: pd.DataFrame, costs: Costs) -> pd.Series:
    """Marked to market at every H4 close, per 1 oz: closed trades' net + the open trade's bid value
    minus its entry fill minus swap charged so far."""
    b = b.reset_index(drop=True)
    close = b["close"].to_numpy(dtype=float)
    t = b["time_utc"]
    close_t = t + (t.shift(-1) - t).fillna(pd.Timedelta(hours=4))
    eq = np.zeros(len(b))
    realised = 0.0
    tr = trades.sort_values("entry_idx").to_dict("records")
    k = 0
    for i in range(len(b)):
        while k < len(tr) and tr[k]["exit_idx"] <= i:          # trade closed at open[i]
            realised += tr[k]["net_usd"]
            k += 1
        value = realised
        if k < len(tr) and tr[k]["entry_idx"] <= i:
            cur = tr[k]
            nights = swap_nights(cur["entry_time"], close_t.iloc[i])
            value += (close[i] - costs.slippage_usd) - cur["entry_fill"] + nights * costs.swap_usd_per_night
        eq[i] = value          # a trade closed at the period end is valued at the last close, = its net
    return pd.Series(eq, index=pd.DatetimeIndex(close_t))


def max_drawdown(eq: pd.Series) -> float:
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq.to_numpy()]))[1:]
    return float((peak - eq.to_numpy()).max()) if len(eq) else 0.0


def yearly(eq: pd.Series) -> pd.Series:
    """Profit per calendar year from the marked-to-market curve (year-end minus previous year-end)."""
    # the curve is stamped at each candle's close; a candle closing exactly at midnight on 1 January
    # belongs to the year it traded in, so date each point by the instant just before its close
    ends = eq.groupby((eq.index - pd.Timedelta(microseconds=1)).year).last()
    return ends.diff().fillna(ends.iloc[0]) if len(ends) else ends


def summary(trades: pd.DataFrame, eq: pd.Series, b: pd.DataFrame) -> dict:
    years = yearly(eq)
    dd = max_drawdown(eq)
    total = float(eq.iloc[-1]) if len(eq) else 0.0
    span_days = max((b["time_utc"].iloc[-1] - b["time_utc"].iloc[0]).days, 1)
    in_market = trades["hold_days"].sum() / span_days if len(trades) else 0.0
    net = trades["net_usd"] if len(trades) else pd.Series(dtype=float)
    half = 1.96 * net.std(ddof=1) / np.sqrt(len(net)) if len(net) > 1 else np.nan
    return {"trades": len(trades), "trades_per_month": len(trades) / (span_days / 30.44),
            "time_in_market": min(in_market, 1.0), "total_net_usd": total, "max_drawdown_usd": dd,
            "profit_to_drawdown": total / dd if dd > 0 else np.nan, "years": years,
            "years_positive": int((years > 0).sum()), "win_rate": float((net > 0).mean()) if len(net) else np.nan,
            "avg_net_usd": float(net.mean()) if len(net) else np.nan, "ci_low": float(net.mean() - half)
            if len(net) > 1 else np.nan, "ci_high": float(net.mean() + half) if len(net) > 1 else np.nan,
            "avg_hold_days": float(trades["hold_days"].mean()) if len(trades) else np.nan,
            "swap_total_usd": float(trades["swap_usd"].sum()) if len(trades) else 0.0,
            "cost_total_usd": float(trades["cost_usd"].sum()) if len(trades) else 0.0}
