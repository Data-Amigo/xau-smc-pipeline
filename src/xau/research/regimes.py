"""Market anatomy, part 2a: trends, ranges and structure shifts on D1, H4 and H1 (fixed 2026-12-09,
before the first run). A description with measured follow-through, not a strategy.

Labels (each known at the candle's close, never later):
* Structure trend = the existing bias rule (xau.engine.bias): the last close beyond a confirmed swing
  high (up) or swing low (down), swing_n = 3 on every timeframe.
* Structure shift = the candle where that trend flips (up -> down or down -> up).
* Trend strength S = t-statistic of the last 20 candles' log returns: mean / (std / sqrt(20)).
  Sign = direction. Buckets on |S|: weak < 1, moderate 1-2, strong >= 2. The 2 line is "statistically
  significant"; research across asset classes finds weak trends tend to persist and trends tend to
  revert around the point they become significant (Schmidhuber et al., arXiv 2501.16772).
* Sideways = Kaufman efficiency ratio over 20 candles (net move / total distance travelled) in the
  lowest third of the period; the thirds are cut on the period's own values (descriptive).

Measures (move = close-to-close in that timeframe's ATR at the starting candle, in the direction
being tested; forward windows never read past the period end):
1. landscape: time in each state, how long structure trends last, flips per month
2. persistence: next 1 / several candles in the trend's direction, by strength bucket and direction,
   next to plain long and short over the same horizons (gold rose in 2021-2024)
3. alignment: at each H4 close, D1 + H4 + H1 structure all up / all down / mixed, next day's move
4. ranges: does the next candle continue or reverse the last one, by efficiency-ratio third
5. structure shifts: move in the new direction after a D1 / H4 flip, vs random entries

95% intervals use Newey-West standard errors (lag = horizon - 1) because overlapping forward windows
from consecutive candles are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.engine.bias import h4_context

LOOKBACK = 20
SWING_N = 3
HORIZONS = {"D1": {"1d": 1, "5d": 5}, "H4": {"4h": 1, "1d": 6, "5d": 30}, "H1": {"1h": 1, "4h": 4, "1d": 24}}
TF_MINUTES = {"D1": 1440, "H4": 240, "H1": 60}
BUCKETS = ["weak", "moderate", "strong"]


def trend_strength(close: pd.Series, lookback: int = LOOKBACK) -> pd.Series:
    r = np.log(close.astype(float)).diff()
    sd = r.rolling(lookback).std()
    return r.rolling(lookback).mean() / (sd / np.sqrt(lookback)).replace(0, np.nan)


def efficiency_ratio(close: pd.Series, lookback: int = LOOKBACK) -> pd.Series:
    path = close.diff().abs().rolling(lookback).sum()
    return (close - close.shift(lookback)).abs() / path.replace(0, np.nan)


def strength_bucket(s: pd.Series) -> pd.Series:
    a = s.abs()
    return pd.Series(np.select([a < 1, a < 2, a >= 2], BUCKETS, default=None), index=s.index, dtype=object)


def label(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Add structure trend, flips, strength, efficiency ratio and forward moves to one timeframe."""
    b = bars.reset_index(drop=True).copy()
    ctx = h4_context(b, SWING_N, timeframe_minutes=TF_MINUTES[tf])
    b["known_at"] = ctx["known_at"].to_numpy()
    b["structure"] = ctx["h4_bias"].to_numpy()
    prev = b["structure"].ffill().shift(1)
    b["flip"] = b["structure"].notna() & prev.notna() & (b["structure"] != prev)
    b["strength"] = trend_strength(b["close"])
    b["bucket"] = strength_bucket(b["strength"])
    b["er"] = efficiency_ratio(b["close"])
    c, a = b["close"].to_numpy(dtype=float), b["atr"].to_numpy(dtype=float)
    for name, h in HORIZONS[tf].items():
        fwd = np.full(len(b), np.nan)
        fwd[:-h] = (c[h:] - c[:-h]) / a[:-h]
        b[f"fwd_{name}"] = fwd
    b["last_move"] = (b["close"] - b["close"].shift(1)) / b["atr"]
    b["year"] = b["time_utc"].dt.year
    return b


def hac_ci(x: pd.Series | np.ndarray, lag: int) -> tuple[float, float, float, int]:
    """Mean with a Newey-West 95% interval (Bartlett weights). Returns mean, low, high, n."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 3:
        return (float(x.mean()) if n else np.nan, np.nan, np.nan, n)
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    se = np.sqrt(max(var, 0) / n)
    return float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se), n


def landscape(b: pd.DataFrame, tf: str) -> dict:
    s = b["structure"]
    runs = (s != s.shift()).cumsum()[s.notna()]
    lengths = runs.value_counts()
    bars_per_day = 1440 / TF_MINUTES[tf]
    months = max((b["time_utc"].iloc[-1] - b["time_utc"].iloc[0]).days / 30.44, 1)
    return {
        "timeframe": tf, "candles": len(b),
        "structure_up": (s == "up").mean(), "structure_down": (s == "down").mean(),
        "weak": (b["bucket"] == "weak").mean(), "moderate": (b["bucket"] == "moderate").mean(),
        "strong": (b["bucket"] == "strong").mean(),
        "median_trend_days": float(lengths.median() / bars_per_day) if len(lengths) else np.nan,
        "flips_per_month": float(b["flip"].sum() / months),
    }


def _row(label: str, x: pd.Series, lag: int) -> dict:
    m, lo, hi, n = hac_ci(x, lag)
    return {"group": label, "n": n, "move_atr": m, "ci_low": lo, "ci_high": hi,
            "pct_positive": float((pd.Series(x).dropna() > 0).mean()) if n else np.nan}


def persistence(b: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Forward move in the trend's direction, by strength bucket x direction, plus plain long / short."""
    rows = []
    for hz, h in HORIZONS[tf].items():
        fwd = b[f"fwd_{hz}"]
        sign = np.sign(b["strength"])
        for bucket in BUCKETS:
            for side, sgn in (("up", 1), ("down", -1)):
                m = (b["bucket"] == bucket) & (sign == sgn)
                rows.append({"horizon": hz, **_row(f"{bucket} {side}trend", fwd[m] * sgn, h - 1)})
        for side, sgn in (("up", 1), ("down", -1)):
            m = b["structure"] == side
            rows.append({"horizon": hz, **_row(f"structure {side}", fwd[m] * sgn, h - 1)})
        rows.append({"horizon": hz, **_row("plain long (any candle)", fwd, h - 1)})
        rows.append({"horizon": hz, **_row("plain short (any candle)", -fwd, h - 1)})
    return pd.DataFrame(rows)


def persistence_by_year(b: pd.DataFrame, tf: str, hz: str) -> pd.DataFrame:
    sign = np.sign(b["strength"])
    move = b[f"fwd_{hz}"] * sign
    t = b.assign(move=move).dropna(subset=["bucket", "move"])
    return t.pivot_table(index="year", columns="bucket", values="move", aggfunc="mean").reindex(columns=BUCKETS)


def alignment(h4: pd.DataFrame, d1: pd.DataFrame, h1: pd.DataFrame) -> pd.DataFrame:
    """At each H4 close: D1, H4 and H1 structure as known then; next 4h and next day in H4 terms."""
    base = h4[["known_at", "structure", "fwd_4h", "fwd_1d"]].rename(columns={"structure": "h4"})
    base = base.dropna(subset=["known_at"]).sort_values("known_at")
    for name, df in (("d1", d1), ("h1", h1)):
        ctx = df[["known_at", "structure"]].dropna(subset=["known_at"]).sort_values("known_at")
        base = pd.merge_asof(base, ctx.rename(columns={"structure": name}), on="known_at", direction="backward")
    state = np.where((base["d1"] == "up") & (base["h4"] == "up") & (base["h1"] == "up"), "all up",
                     np.where((base["d1"] == "down") & (base["h4"] == "down") & (base["h1"] == "down"), "all down",
                              "mixed"))
    base["state"] = state
    rows = []
    for hz, h in (("4h", 1), ("1d", 6)):
        for st, sgn in (("all up", 1), ("all down", -1)):
            m = base["state"] == st
            rows.append({"horizon": hz, **_row(f"{st} (move in that direction)", base.loc[m, f"fwd_{hz}"] * sgn, h - 1)})
        for side, sgn in (("up", 1), ("down", -1)):
            m = base["h4"] == side
            rows.append({"horizon": hz, **_row(f"H4 {side} alone", base.loc[m, f"fwd_{hz}"] * sgn, h - 1)})
        m = base["state"] == "mixed"
        rows.append({"horizon": hz, **_row("mixed (plain long)", base.loc[m, f"fwd_{hz}"], h - 1)})
    out = pd.DataFrame(rows)
    out.attrs["share"] = base["state"].value_counts(normalize=True).to_dict()
    return out


def range_behaviour(b: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Next candle in the direction of the last one, by efficiency-ratio third (negative = reversal)."""
    first_hz, _ = next(iter(HORIZONS[tf].items()))
    t = b.dropna(subset=["er", "last_move", f"fwd_{first_hz}"])
    t = t[t["last_move"] != 0]
    cuts = t["er"].quantile([1 / 3, 2 / 3]).to_numpy()
    third = np.select([t["er"] <= cuts[0], t["er"] <= cuts[1]], ["sideways (low ER)", "middle"], "trending (high ER)")
    cont = t[f"fwd_{first_hz}"] * np.sign(t["last_move"])
    rows = [_row(name, cont[third == name], 0) for name in ("sideways (low ER)", "middle", "trending (high ER)")]
    out = pd.DataFrame(rows)
    out.attrs["cuts"] = cuts
    return out
