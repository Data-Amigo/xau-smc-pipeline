"""Performance in R: the numbers that decide whether a variant has an edge (Master Spec: testing protocol)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def r_metrics(trades: pd.DataFrame, months: int) -> dict:
    taken = trades[trades["status"] == "taken"].sort_values("exit_idx", kind="stable")
    r = taken["outcome_r"].to_numpy(dtype=float)
    n = len(r)
    out: dict = {
        "candidates": int(len(trades)),
        "trades": n,
        "per_month": round(n / months, 2) if months else None,
        "skipped": trades.loc[trades["status"] != "taken", "reason"].value_counts().to_dict(),
    }
    if n == 0:
        return out
    wins, losses = r[r > 0], r[r <= 0]
    equity = np.cumsum(r)
    dd = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:] - equity
    streak = longest = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        longest = max(longest, streak)
    by_dir = taken.groupby("direction")["outcome_r"].agg(["count", "mean", "sum"]).round(3)
    by_year = taken.assign(year=pd.to_datetime(taken["entry_time"]).dt.year).groupby("year")["outcome_r"].agg(
        ["count", "mean", "sum"]).round(3)
    by_loc = taken.groupby(taken["h4_location"].fillna("unknown"))["outcome_r"].agg(["count", "mean"]).round(3)
    extras = {}
    for col in ("session", "level_group", "h4_aligned", "retested", "weekday"):
        if col in taken and taken[col].notna().any():
            extras[col] = (taken.groupby(taken[col].astype(str))["outcome_r"].agg(["count", "mean"]).round(3)
                           .to_dict(orient="index"))
    averages = {col: round(float(taken[col].astype(float).mean()), 3)
                for col in ("risk_atr", "cost_r", "entry_beyond_atr", "entry_slippage", "bars_held", "body_atr")
                if col in taken and taken[col].notna().any()}
    out.update({
        "breakdowns": extras,
        "averages": averages,
        "win_rate": round(len(wins) / n, 3),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "expectancy_r": round(float(r.mean()), 3),
        "total_r": round(float(r.sum()), 2),
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
        "max_drawdown_r": round(float(dd.max()), 2),
        "longest_losing_streak": int(longest),
        "exit_reasons": taken["exit_reason"].value_counts().to_dict(),
        "by_direction": by_dir.to_dict(orient="index"),
        "by_year": {int(k): v for k, v in by_year.to_dict(orient="index").items()},
        "by_h4_location": by_loc.to_dict(orient="index"),
    })
    return out


def pass_check(metrics: dict, baseline_pct: float | None, criteria: dict, risk_percent: float) -> dict:
    """Spec pass criteria for the build period. Max drawdown is judged in % at the configured risk."""
    n = metrics.get("trades", 0)
    exp = metrics.get("expectancy_r")
    dd_pct = metrics.get("max_drawdown_r", 0) * risk_percent if n else None
    checks = {
        f"at least {criteria['min_trades_build']} trades": n >= criteria["min_trades_build"],
        f"expectancy at least {criteria['min_expectancy_r']}R": exp is not None and exp >= criteria["min_expectancy_r"],
        f"beats {criteria['beat_random_percentile']}% of random runs":
            baseline_pct is not None and baseline_pct >= criteria["beat_random_percentile"],
        f"max drawdown at most {criteria['max_drawdown_pct']}%":
            dd_pct is not None and dd_pct <= criteria["max_drawdown_pct"],
    }
    return {"checks": checks, "passed": all(checks.values()), "max_drawdown_pct_at_risk": dd_pct}
