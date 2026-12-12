"""Chart images of detected setups, for visual review now and for the forward-test record later.

One PNG per setup: candles around the sweep, the swept level, the sweep wick, the MSS level and
candle, the displacement candle and the FVG box, with times in Nairobi (EAT) on the axis and UTC
in the footer (MT5 on Exness shows UTC).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from xau.engine.sessions import to_eat  # noqa: E402

UP, DOWN = "#26a69a", "#ef5350"           # candle colours as on most MT5 / TradingView themes
INK, MUTED, GRID = "#1f2328", "#6e7781", "#eaeef2"
LEVEL, MSS, FVG = "#8250df", "#0969da", "#54aeff"


def _fmt(x: float) -> str:
    return f"{x:,.2f}"


def plot_setup(bars: pd.DataFrame, setup: pd.Series, out_path: Path, timeframe: str,
               before: int = 30, after: int = 15) -> Path:
    """Draw one setup row (from ScanResult.setups) on the bars it came from."""
    i = int(setup["sweep_idx"])
    last = max(i, int(setup["mss_idx"]) if pd.notna(setup["mss_idx"]) else i,
               int(setup["fvg_known_idx"]) if pd.notna(setup["fvg_known_idx"]) else i)
    lo_i, hi_i = max(0, i - before), min(len(bars) - 1, last + after)
    w = bars.iloc[lo_i:hi_i + 1].reset_index(drop=True)
    x = np.arange(len(w))
    rel = lambda idx: int(idx) - lo_i  # noqa: E731

    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=110)
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)

    up = w["close"] >= w["open"]
    colors = np.where(up, UP, DOWN)
    ax.vlines(x, w["low"], w["high"], colors=colors, linewidth=1)
    body_lo = np.minimum(w["open"], w["close"])
    body_h = np.maximum((w["close"] - w["open"]).abs(), 1e-9)
    for xi, b, hgt, col in zip(x, body_lo, body_h, colors, strict=True):
        ax.add_patch(Rectangle((xi - 0.35, b), 0.7, hgt, facecolor=col, edgecolor=col, linewidth=0.6))

    bull = setup["direction"] == "bullish"
    # swept level, from the candle that created it (or the window's start) to the sweep
    origin = int(w["time_utc"].searchsorted(pd.Timestamp(setup["sweep_origin_time"])))
    origin = min(origin, rel(i))
    ax.hlines(setup["sweep_level"], origin, rel(i) + 0.5, colors=LEVEL, linestyles="--", linewidth=1.3)
    ax.annotate(f"Swept {setup['sweep_kind'].replace('_', ' ')} {_fmt(setup['sweep_level'])}",
                (origin + 0.3, setup["sweep_level"]), xytext=(0, -13 if bull else 5), textcoords="offset points",
                color=LEVEL, fontsize=9)
    ax.plot(rel(i), setup["sweep_extreme"], marker="^" if bull else "v", color=LEVEL, markersize=9,
            markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.annotate(f"Sweep {_fmt(setup['sweep_extreme'])}", (rel(i), setup["sweep_extreme"]),
                xytext=(8, -14 if bull else 8), textcoords="offset points", color=LEVEL, fontsize=9)

    if pd.notna(setup["mss_level"]):
        start = max(rel(setup["mss_swing_idx"]), 0)
        end = rel(setup["mss_idx"]) + 0.5 if pd.notna(setup["mss_idx"]) else len(w) - 1
        ax.hlines(setup["mss_level"], start, end, colors=MSS, linewidth=1.4)
        ax.annotate(f"MSS level {_fmt(setup['mss_level'])}", (start, setup["mss_level"]),
                    xytext=(0, 5 if bull else -13), textcoords="offset points", color=MSS, fontsize=9)
    if pd.notna(setup["mss_idx"]):
        m = rel(setup["mss_idx"])
        ax.plot(m, setup["mss_close"], marker="o", color=MSS, markersize=6, markeredgecolor="white", zorder=5)
        ax.annotate(f"MSS close {_fmt(setup['mss_close'])}", (m, setup["mss_close"]),
                    xytext=(8, 6 if bull else -14), textcoords="offset points", color=MSS, fontsize=9)
    if pd.notna(setup["disp_idx"]):
        d = rel(setup["disp_idx"])
        ax.axvspan(d - 0.45, d + 0.45, color=MSS, alpha=0.07, linewidth=0)
    if pd.notna(setup["fvg_low"]):
        f0 = rel(setup["fvg_known_idx"]) - 2
        ax.add_patch(Rectangle((f0 - 0.4, setup["fvg_low"]), len(w) - f0, setup["fvg_high"] - setup["fvg_low"],
                               facecolor=FVG, alpha=0.18, edgecolor=FVG, linewidth=0.8))
        ax.hlines(setup["fvg_mid"], f0 - 0.4, len(w) - 0.6, colors=FVG, linestyles=":", linewidth=1.2)
        ax.annotate(f"FVG {_fmt(setup['fvg_low'])}–{_fmt(setup['fvg_high'])}  mid {_fmt(setup['fvg_mid'])}",
                    (len(w) - 1, setup["fvg_high"] if bull else setup["fvg_low"]),
                    xytext=(-4, 4 if bull else -12), textcoords="offset points", ha="right", color=INK, fontsize=9)

    eat = to_eat(w["time_utc"])
    step = max(1, len(w) // 10)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(eat.dt.strftime("%H:%M").iloc[::step], color=MUTED, fontsize=9)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax.set_xlim(-1, len(w))
    ax.set_xlabel("Nairobi time (EAT)", color=MUTED, fontsize=9)

    when = pd.Timestamp(setup["sweep_time_eat"])
    side = "Bullish" if bull else "Bearish"
    title = f"{side} setup · {timeframe} · {when:%a %d %b %Y} · sweep {when:%H:%M} EAT"
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    facts = [f"status {setup['status']}", f"depth {setup['sweep_depth_atr']:.2f}×ATR"]
    if pd.notna(setup.get("disp_body_atr")):
        facts.append(f"displacement body {setup['disp_body_atr']:.2f}×ATR")
    if "h4_bias" in setup and pd.notna(setup.get("h4_bias")):
        facts.append(f"H4 bias {setup['h4_bias']}")
    if "h4_location" in setup and pd.notna(setup.get("h4_location")):
        facts.append(f"H4 {setup['h4_location']}")
    sess = setup.get("sweep_session")
    facts.append(f"session {sess if isinstance(sess, str) else 'outside'}")
    ax.text(0, 1.02, " · ".join(facts), transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.text(0.01, 0.01, f"MT5 (UTC): sweep candle {pd.Timestamp(setup['sweep_time_utc']):%Y.%m.%d %H:%M}",
             color=MUTED, fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def pick_for_review(setups: pd.DataFrame, k: int, seed: int = 7) -> pd.DataFrame:
    """k confirmed setups spread across the period (every n-th after a seeded shuffle within buckets),
    so the review is not just the most recent week."""
    confirmed = setups[setups["status"] == "confirmed"].reset_index(drop=True)
    if len(confirmed) <= k:
        return confirmed
    buckets = np.array_split(np.arange(len(confirmed)), k)
    rng = np.random.default_rng(seed)
    return confirmed.iloc[[int(rng.choice(b)) for b in buckets]]


SERIES = ["#0969da", "#bf3989", "#1a7f37", "#9a6700"]     # fixed order per variant


def plot_equity_r(curves: dict[str, pd.DataFrame], out_path: Path, title: str) -> Path:
    """Cumulative R over time, one line per variant (curves: variant -> trades with exit_time, outcome_r)."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=110)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.axhline(0, color=MUTED, linewidth=1)
    for (name, tr), color in zip(curves.items(), SERIES, strict=False):
        if tr.empty:
            continue
        tr = tr.sort_values("exit_time")
        t = pd.concat([pd.to_datetime(tr["entry_time"]).iloc[:1], pd.to_datetime(tr["exit_time"])], ignore_index=True)
        cum = pd.concat([pd.Series([0.0]), tr["outcome_r"].cumsum()], ignore_index=True)
        ax.step(t, cum, where="post", color=color, linewidth=2, label=f"{name} ({len(tr)} trades)")
        ax.annotate(f"{name} {cum.iloc[-1]:+.1f}R", (t.iloc[-1], cum.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.set_ylabel("Cumulative result (R)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_signal_study(signal: pd.DataFrame, random: pd.DataFrame, out_path: Path, title: str,
                      hurdle_atr: float | None = None, labels: dict[str, str] | None = None,
                      signal_name: str = "Breakout signals", random_name: str = "Random candles") -> Path:
    """Two panels over time since the signal: edge ratio, and average move with its 95% interval,
    for the signal and for random candles."""
    labels = labels or {"15": "15m", "30": "30m", "60": "1h", "120": "2h", "240": "4h", "session_end": "session end"}
    keys = [h for h in signal["horizon"] if h in set(random["horizon"])]
    x = np.arange(len(keys))
    s = signal.set_index("horizon").loc[keys]
    r = random.set_index("horizon").loc[keys]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=110)
    for ax in (a1, a2):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels([labels.get(k, k) for k in keys], color=MUTED, fontsize=9)
        ax.tick_params(axis="y", colors=MUTED, labelsize=9)
    a1.axhline(1.0, color=MUTED, linewidth=1)
    a1.plot(x, s["edge_ratio"], color=SERIES[0], linewidth=2, marker="o", markersize=5, label=signal_name)
    a1.plot(x, r["edge_ratio"], color=MUTED, linewidth=2, marker="o", markersize=5, label=random_name)
    a1.set_title("Edge ratio (MFE / MAE)", loc="left", color=INK, fontsize=11)
    a1.legend(frameon=False, fontsize=9)
    a2.axhline(0.0, color=MUTED, linewidth=1)
    a2.fill_between(x, s["ci_low"], s["ci_high"], color=SERIES[0], alpha=0.15, linewidth=0)
    a2.plot(x, s["avg_move_atr"], color=SERIES[0], linewidth=2, marker="o", markersize=5, label=signal_name)
    a2.plot(x, r["avg_move_atr"], color=MUTED, linewidth=2, marker="o", markersize=5, label=random_name)
    if hurdle_atr is not None and np.isfinite(hurdle_atr):
        a2.axhline(hurdle_atr, color=DOWN, linewidth=1.2, linestyle="--")
        a2.annotate(f"cost hurdle {hurdle_atr:.2f} ATR", (x[-1], hurdle_atr), xytext=(0, 4),
                    textcoords="offset points", ha="right", color=DOWN, fontsize=9)
    a2.set_title("Average move in the signal direction (ATR, 95% interval)", loc="left", color=INK, fontsize=11)
    a2.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


TRADE_GROUPS = {
    "win": "hit the 2R target",
    "near_miss": "went +1R or more in favour, then hit the stop",
    "quick_loss": "never got +0.3R in favour before the stop",
}


def trade_group(trade: pd.Series) -> str | None:
    if trade.get("status") != "taken":
        return None
    if trade["exit_reason"] == "target":
        return "win"
    if trade["exit_reason"] == "stop":
        if trade["mfe_r"] >= 1.0:
            return "near_miss"
        if trade["mfe_r"] < 0.3:
            return "quick_loss"
    return None


def pick_trades(trades: pd.DataFrame, k: int, seed: int = 7) -> pd.DataFrame:
    """Up to k trades per review group, spread across the period."""
    t = trades.assign(group=trades.apply(trade_group, axis=1)).dropna(subset=["group"])
    out = []
    for g in TRADE_GROUPS:
        sub = t[t["group"] == g].sort_values("entry_time").reset_index(drop=True)
        out.append(sub if len(sub) <= k else pick_for_review(sub.assign(status="confirmed"), k, seed))
    return pd.concat(out, ignore_index=True) if out else t.iloc[:0]


def plot_trade(bars: pd.DataFrame, trade: pd.Series, out_path: Path, timeframe: str,
               before: int = 30, after: int = 8, max_hold: int = 120) -> Path:
    """One backtest trade on its candles: swept level and sweep wick, MSS level, FVG box, entry,
    stop and target zones, the exit, and how far price went for and against it (in R)."""
    t = bars["time_utc"]
    sweep_i = int(t.searchsorted(pd.Timestamp(trade["sweep_time_utc"])))
    entry_i = int(t.searchsorted(pd.Timestamp(trade["entry_time"])))
    exit_i = int(t.searchsorted(pd.Timestamp(trade["exit_time"])))
    lo_i = max(0, sweep_i - before)
    hi_i = min(len(bars) - 1, min(exit_i, entry_i + max_hold) + after)
    w = bars.iloc[lo_i:hi_i + 1].reset_index(drop=True)
    x = np.arange(len(w))
    rel = lambda idx: int(idx) - lo_i  # noqa: E731
    long = trade["direction"] == "long"

    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=110)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    up = w["close"] >= w["open"]
    colors = np.where(up, UP, DOWN)
    ax.vlines(x, w["low"], w["high"], colors=colors, linewidth=1)
    for xi, b, hgt, col in zip(x, np.minimum(w["open"], w["close"]),
                               np.maximum((w["close"] - w["open"]).abs(), 1e-9), colors, strict=True):
        ax.add_patch(Rectangle((xi - 0.35, b), 0.7, hgt, facecolor=col, edgecolor=col, linewidth=0.6))

    s = rel(sweep_i)
    ax.hlines(trade["sweep_level"], 0, s + 0.5, colors=LEVEL, linestyles="--", linewidth=1.3)
    ax.annotate(f"Swept {str(trade['sweep_kind']).replace('_', ' ')} {_fmt(trade['sweep_level'])}",
                (0.3, trade["sweep_level"]), xytext=(0, -13 if long else 5), textcoords="offset points",
                color=LEVEL, fontsize=9)
    ax.plot(s, trade["sweep_extreme"], marker="^" if long else "v", color=LEVEL, markersize=9,
            markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    if pd.notna(trade.get("mss_level")):
        ax.hlines(trade["mss_level"], s, rel(entry_i), colors=MSS, linewidth=1.4)
        ax.annotate(f"MSS {_fmt(trade['mss_level'])}", (s, trade["mss_level"]), xytext=(0, 5 if long else -13),
                    textcoords="offset points", color=MSS, fontsize=9)
    if pd.notna(trade.get("fvg_low")) and pd.notna(trade.get("fvg_high")):
        ax.add_patch(Rectangle((s, trade["fvg_low"]), rel(entry_i) - s + 0.5, trade["fvg_high"] - trade["fvg_low"],
                               facecolor=FVG, alpha=0.2, edgecolor=FVG, linewidth=0.8))

    e, xe = rel(entry_i), min(rel(exit_i), len(w) - 1)
    span = max(xe - e, 1) + 0.5
    ax.add_patch(Rectangle((e - 0.4, min(trade["entry"], trade["stop"])), span, abs(trade["entry"] - trade["stop"]),
                           facecolor=DOWN, alpha=0.10, linewidth=0))
    ax.add_patch(Rectangle((e - 0.4, min(trade["entry"], trade["target"])), span,
                           abs(trade["target"] - trade["entry"]), facecolor=UP, alpha=0.10, linewidth=0))
    for price, label, col in ((trade["entry"], "Entry", INK), (trade["stop"], "Stop", DOWN),
                              (trade["target"], "Target 2R", UP)):
        ax.hlines(price, e - 0.4, e - 0.4 + span, colors=col, linewidth=1.3)
        ax.annotate(f"{label} {_fmt(price)}", (e - 0.4 + span, price), xytext=(12, -3), textcoords="offset points",
                    color=col, fontsize=9)
    ax.plot(e, trade["entry"], marker=">", color=INK, markersize=8, zorder=6)
    ax.plot(xe, trade["exit"], marker="X", color=UP if trade["outcome_r"] > 0 else DOWN, markersize=10,
            markeredgecolor="white", zorder=6)
    if exit_i > entry_i + max_hold:
        ax.annotate("exit later (chart cut)", (len(w) - 1, trade["exit"]), ha="right", color=MUTED, fontsize=9)

    eat = to_eat(w["time_utc"])
    step = max(1, len(w) // 12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(eat.dt.strftime("%d %b\n%H:%M").iloc[::step], color=MUTED, fontsize=8)
    ax.tick_params(axis="y", colors=MUTED, labelsize=9)
    ax.set_xlim(-1, len(w) + 4)
    ax.set_xlabel("Nairobi time (EAT)", color=MUTED, fontsize=9)
    group = trade_group(trade)
    when = pd.Timestamp(trade["entry_time"]).tz_convert("Africa/Nairobi")
    ax.set_title(f"{trade['variant']} {trade['direction']} · {timeframe} · {when:%a %d %b %Y %H:%M} EAT · "
                 f"{trade['outcome_r']:+.2f}R ({TRADE_GROUPS.get(group, trade['exit_reason'])})",
                 loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    facts = [f"stop {trade['risk_atr']:.1f}×ATR (${trade['risk']:.2f})",
             f"best +{trade['mfe_r']:.2f}R", f"worst {trade['mae_r']:+.2f}R",
             f"H4 bias {trade.get('h4_bias')}", f"H4 {trade.get('h4_location')}"]
    ax.text(0, 1.02, " · ".join(facts), transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.text(0.01, 0.01, f"MT5 (UTC): entry candle {pd.Timestamp(trade['entry_time']):%Y.%m.%d %H:%M}",
             color=MUTED, fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def _clean_axes(ax) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_anatomy_clock(slots: pd.DataFrame, order: list[str], out_path: Path, title: str) -> Path:
    """Two panels over the trading day in Nairobi time: activity (average 30-min range, UK winter vs
    UK summer) and direction (average 30-min move with 95% interval, all year)."""
    x = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8), dpi=110, sharex=True)
    for ax in (a1, a2):
        _clean_axes(ax)
    for season, color in (("UK winter", SERIES[0]), ("UK summer", SERIES[1])):
        s = slots[slots["season"] == season].set_index("eat_slot").reindex(order)
        a1.plot(x, s["range_atr"], color=color, linewidth=2, label=season)
    a1.set_title("Activity: average 30-minute range (× daily ATR)", loc="left", color=INK, fontsize=11)
    a1.legend(frameon=False, fontsize=9)
    s = slots[slots["season"] == "all year"].set_index("eat_slot").reindex(order)
    a2.axhline(0, color=MUTED, linewidth=1)
    colors = [UP if v > 0 else DOWN for v in s["move_atr"].fillna(0)]
    a2.bar(x, s["move_atr"], width=0.7, color=colors, alpha=0.85)
    a2.vlines(x, s["ci_low"], s["ci_high"], color=INK, linewidth=0.8)
    a2.set_title("Direction: average 30-minute move (× daily ATR) with 95% interval, all year", loc="left",
                 color=INK, fontsize=11)
    a2.set_xticks(x[::2])
    a2.set_xticklabels(order[::2], rotation=0, fontsize=8, color=MUTED)
    a2.set_xlabel("Nairobi time (EAT) · trading day runs 03:00 → 03:00", color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_day_extremes(ext: pd.DataFrame, out_path: Path, title: str) -> Path:
    """Share of days whose high / low was made in each Nairobi-time hour (trading-day order)."""
    hours = [(3 + i) % 24 for i in range(24)]
    hi = ext["high_eat_hour"].value_counts(normalize=True).reindex(hours, fill_value=0)
    lo = ext["low_eat_hour"].value_counts(normalize=True).reindex(hours, fill_value=0)
    x = np.arange(24)
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=110)
    _clean_axes(ax)
    ax.bar(x - 0.2, hi.to_numpy() * 100, width=0.38, color=SERIES[0], label="Day's high made in this hour")
    ax.bar(x + 0.2, lo.to_numpy() * 100, width=0.38, color=SERIES[1], label="Day's low made in this hour")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h:02d}:00" for h in hours], fontsize=8, color=MUTED)
    ax.set_ylabel("% of days", color=MUTED, fontsize=9)
    ax.set_xlabel("Nairobi time (EAT)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_persistence(tables: dict[str, pd.DataFrame], out_path: Path, title: str) -> Path:
    """One panel per timeframe: move in the trend's direction by strength bucket (up / down trends),
    with 95% intervals and the plain long / short lines for the same horizon."""
    fig, axes = plt.subplots(1, len(tables), figsize=(6.5 * len(tables), 4.8), dpi=110, squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items(), strict=True):
        _clean_axes(ax)
        x = np.arange(3)
        for k, (side, color) in enumerate((("up", SERIES[0]), ("down", SERIES[1]))):
            rows = [t[t["group"] == f"{b} {side}trend"].iloc[0] for b in ("weak", "moderate", "strong")]
            m = np.array([r["move_atr"] for r in rows])
            lo = np.array([r["ci_low"] for r in rows])
            hi = np.array([r["ci_high"] for r in rows])
            xs = x + (k - 0.5) * 0.36
            ax.bar(xs, m, width=0.34, color=color, label=f"{side}trend: move in trend direction")
            ax.vlines(xs, lo, hi, color=INK, linewidth=1)
        ax.axhline(0, color=MUTED, linewidth=1)
        for grp, ls in (("plain long (any candle)", "--"), ("plain short (any candle)", ":")):
            v = t[t["group"] == grp]["move_atr"].iloc[0]
            ax.axhline(v, color=MUTED, linestyle=ls, linewidth=1.2, label=grp)
        ax.set_xticks(x)
        ax.set_xticklabels(["weak |S|<1", "moderate 1-2", "strong |S|≥2"], color=MUTED, fontsize=9)
        ax.set_ylabel("move (× ATR of that timeframe)", color=MUTED, fontsize=9)
        ax.set_title(name, loc="left", color=INK, fontsize=11)
    axes[0][0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_equity_usd(curves: dict[str, pd.Series], out_path: Path, title: str,
                    in_market: pd.DataFrame | None = None,
                    ylabel: str = "Profit per 1 oz (USD), after costs") -> Path:
    """Profit per 1 oz over time (marked to market), one line per approach; optional shading for the
    periods a strategy holds a position (in_market: entry_time / exit_time)."""
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=110)
    _clean_axes(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.axhline(0, color=MUTED, linewidth=1)
    if in_market is not None:
        for r in in_market.itertuples(index=False):
            ax.axvspan(r.entry_time, r.exit_time, color=SERIES[0], alpha=0.07, linewidth=0)
    for (name, eq), color in zip(curves.items(), SERIES, strict=False):
        ax.plot(eq.index, eq.to_numpy(), color=color, linewidth=1.8, label=name)
        ax.annotate(f"{name} {eq.iloc[-1]:+,.0f}", (eq.index[-1], eq.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def plot_turtle_trade(daily: pd.DataFrame, levels: pd.DataFrame, trade: pd.Series, out_path: Path,
                      entry_days: int, exit_days: int, before: int = 40, after: int = 8) -> Path:
    """One Turtle trade on daily candles, for checking by hand against MT5: the entry channel it
    broke, the exit channel that closed it, the 2N stop from the first Unit, every Unit's fill and
    the exit. Days are trading days in UTC (MT5 server time on Exness)."""
    d = daily.reset_index(drop=True)
    lv = levels.reset_index(drop=True)
    days = d["time_utc"]
    e_day = pd.Timestamp(trade["entry_time"]).floor("D")
    x_day = pd.Timestamp(trade["exit_time"]).floor("D")
    ei = int(days.searchsorted(e_day))
    xi = min(int(days.searchsorted(x_day)), len(d) - 1)
    lo_i, hi_i = max(0, ei - before), min(len(d) - 1, xi + after)
    w, wl = d.iloc[lo_i:hi_i + 1].reset_index(drop=True), lv.iloc[lo_i:hi_i + 1].reset_index(drop=True)
    x = np.arange(len(w))
    long = trade["direction"] == "long"
    fig, ax = plt.subplots(figsize=(13, 6.4), dpi=110)
    _clean_axes(ax)
    up = w["close"] >= w["open"]
    colors = np.where(up, UP, DOWN)
    ax.vlines(x, w["low"], w["high"], colors=colors, linewidth=1)
    for xi_, b_, hgt, col in zip(x, np.minimum(w["open"], w["close"]), np.maximum((w["close"] - w["open"]).abs(),
                                                                                1e-9), colors, strict=True):
        ax.add_patch(Rectangle((xi_ - 0.35, b_), 0.7, hgt, facecolor=col, edgecolor=col, linewidth=0.6))
    ent_col = f"hi{entry_days}" if long else f"lo{entry_days}"
    ext_col = f"lo{exit_days}" if long else f"hi{exit_days}"
    ax.step(x, wl[ent_col], where="mid", color=LEVEL, linewidth=1.2, linestyle="--",
            label=f"{entry_days}-day {'high' if long else 'low'} (entry channel)")
    ax.step(x, wl[ext_col], where="mid", color=MSS, linewidth=1.2, linestyle=":",
            label=f"{exit_days}-day {'low' if long else 'high'} (exit channel)")
    e_rel, x_rel = ei - lo_i, xi - lo_i
    stop0 = trade["entry_price"] - (2 if long else -2) * trade["n_at_entry"]
    ax.hlines(stop0, e_rel - 0.4, x_rel + 0.4, colors=DOWN, linewidth=1.2, label="2N stop from the first Unit")
    ax.plot(e_rel, trade["entry_price"], marker="^" if long else "v", color=INK, markersize=10, zorder=6,
            label=f"entry {_fmt(trade['entry_price'])} ({int(trade['units'])} Unit(s))")
    ax.plot(x_rel, trade["exit_price"], marker="X", color=UP if trade["net_usd"] > 0 else DOWN, markersize=11,
            markeredgecolor="white", zorder=6, label=f"exit {_fmt(trade['exit_price'])} ({trade['exit_reason']})")
    step = max(1, len(w) // 12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(w["time_utc"].dt.strftime("%d %b\n%Y").iloc[::step], color=MUTED, fontsize=8)
    ax.set_xlim(-1, len(w) + 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    label = trade["system"] if trade["kind"] == trade["system"] else f"{trade['system']} {trade['kind']}"
    ax.set_title(f"{label} {trade['direction']} · entered "
                 f"{pd.Timestamp(trade['entry_time']):%Y.%m.%d %H:%M} UTC · N {trade['n_at_entry']:.2f} · "
                 f"{trade['unit_lots']:.2f} lot per Unit · net {trade['net_usd']:+,.0f} USD ({trade['net_r']:+.2f}R)",
                 loc="left", color=INK, fontsize=11, fontweight="bold")
    fig.text(0.01, 0.01, "Daily candles by trading day, 00:00-24:00 UTC (= MT5 server time). Check: entry just "
             "beyond the dashed channel, exit at the dotted channel or the red stop.", color=MUTED, fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path
