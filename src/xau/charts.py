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
                      hurdle_atr: float | None = None) -> Path:
    """Two panels over time since the signal: edge ratio, and average move with its 95% interval,
    for the signal and for random candles."""
    labels = {"15": "15m", "30": "30m", "60": "1h", "120": "2h", "240": "4h", "session_end": "session end"}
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
    a1.plot(x, s["edge_ratio"], color=SERIES[0], linewidth=2, marker="o", markersize=5, label="Breakout signals")
    a1.plot(x, r["edge_ratio"], color=MUTED, linewidth=2, marker="o", markersize=5, label="Random candles")
    a1.set_title("Edge ratio (MFE / MAE)", loc="left", color=INK, fontsize=11)
    a1.legend(frameon=False, fontsize=9)
    a2.axhline(0.0, color=MUTED, linewidth=1)
    a2.fill_between(x, s["ci_low"], s["ci_high"], color=SERIES[0], alpha=0.15, linewidth=0)
    a2.plot(x, s["avg_move_atr"], color=SERIES[0], linewidth=2, marker="o", markersize=5, label="Breakout signals")
    a2.plot(x, r["avg_move_atr"], color=MUTED, linewidth=2, marker="o", markersize=5, label="Random candles")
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
