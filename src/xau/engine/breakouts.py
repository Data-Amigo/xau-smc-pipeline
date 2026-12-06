"""Breakouts through liquidity: the setups of Strategy D ("break and continue").

When stop orders resting at a level are triggered, they push price further in the same direction
(Osler 2005, "price cascades"). A breakout here is a candle that *closes* through a live liquidity
pool (the first candle to decide it, outcome "broken") while the candle before closed on the near
side. A gap that opens beyond the level does not count: nothing was crossed on this candle.

Breaking a level above price (buy-side liquidity: buy stops) is bullish; breaking a level below
(sell-side liquidity: sell stops) is bearish. If one candle breaks several levels on the same side,
it is one breakout, measured from the nearest level (the one closest to the close); every broken
kind is kept in `level_kinds`.

Everything is recorded so the data can show what matters: the candle's strength in ATR, how far it
closed beyond the level, which kinds of level, session, hour, weekday and the H4 context.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.engine.sessions import to_eat

BREAKOUT_COLUMNS = [
    "idx", "time_utc", "time_eat", "direction", "level", "level_kinds", "level_group", "n_levels",
    "open", "high", "low", "close", "atr_ref", "body_atr", "range_atr", "beyond_atr", "session",
    "hour_utc", "weekday", "h4_bias", "h4_location", "h4_aligned",
]


def find_breakouts(df: pd.DataFrame, pools: pd.DataFrame, atr_prev: np.ndarray) -> pd.DataFrame:
    """One row per breakout candle and side. `pools` = resolved pools (with outcome, decided_idx)."""
    broken = pools[(pools["outcome"] == "broken") & (pools["decided_idx"] > 0)]
    if broken.empty:
        return pd.DataFrame(columns=BREAKOUT_COLUMNS)
    o, h = df["open"].to_numpy(dtype=float), df["high"].to_numpy(dtype=float)
    lo, c = df["low"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float)
    b = broken["decided_idx"].to_numpy(dtype=int)
    lvl = broken["level"].to_numpy(dtype=float)
    up = (broken["side"] == "high").to_numpy()
    crossed = np.where(up, c[b - 1] <= lvl, c[b - 1] >= lvl)
    cand = broken[crossed].assign(_b=b[crossed])
    if cand.empty:
        return pd.DataFrame(columns=BREAKOUT_COLUMNS)

    rows = []
    for (i, side), g in cand.groupby(["_b", "side"], sort=True):
        bull = side == "high"
        level = float(g["level"].max() if bull else g["level"].min())
        kinds = sorted(set(g["kind"]))
        rounds = [k.startswith("round") for k in kinds]
        group = "round" if all(rounds) else ("structure" if not any(rounds) else "both")
        ruler = atr_prev[i]
        body = (c[i] - o[i]) if bull else (o[i] - c[i])
        beyond = (c[i] - level) if bull else (level - c[i])
        rows.append({
            "idx": int(i), "direction": "bullish" if bull else "bearish", "level": level,
            "level_kinds": "+".join(kinds), "level_group": group, "n_levels": len(g),
            "open": o[i], "high": h[i], "low": lo[i], "close": c[i], "atr_ref": ruler,
            "body_atr": body / ruler, "range_atr": (h[i] - lo[i]) / ruler, "beyond_atr": beyond / ruler,
        })
    out = pd.DataFrame(rows)
    times = df["time_utc"].reset_index(drop=True)
    out["time_utc"] = times.iloc[out["idx"]].to_numpy()
    out["time_eat"] = to_eat(out["time_utc"])
    out["session"] = df["session"].iloc[out["idx"]].to_numpy() if "session" in df else None
    out["hour_utc"] = out["time_utc"].dt.hour
    out["weekday"] = out["time_utc"].dt.day_name().str[:3]
    if "h4_bias" in df:
        out["h4_bias"] = df["h4_bias"].iloc[out["idx"]].to_numpy()
        eq = df["h4_equilibrium"].iloc[out["idx"]].to_numpy(dtype=float)
        out["h4_location"] = np.where(np.isfinite(eq), np.where(out["close"] < eq, "discount", "premium"), None)
        out["h4_aligned"] = np.where(out["h4_bias"].isna(), None,
                                     ((out["direction"] == "bullish") & (out["h4_bias"] == "up"))
                                     | ((out["direction"] == "bearish") & (out["h4_bias"] == "down")))
    else:
        out["h4_bias"] = out["h4_location"] = out["h4_aligned"] = None
    out = out[np.isfinite(out["atr_ref"])].reset_index(drop=True)
    return out[BREAKOUT_COLUMNS]
