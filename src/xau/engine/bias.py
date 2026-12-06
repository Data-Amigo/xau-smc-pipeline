"""H4 context: bias and premium/discount (Master Spec: shared definitions).

* Bias = direction of the last H4 break of structure: an H4 candle *closing* above the most recent
  confirmed swing high turns the bias up; closing below the most recent confirmed swing low turns it
  down. Each swing can trigger only once. Before the first break the bias is unknown (None).
* Current H4 swing range (the dealing range) follows the trend, so its 50% line moves with price:
  - bias up:   from the protected low (latest confirmed swing low) to the highest high since it
  - bias down: from the protected high (latest confirmed swing high) to the lowest low since it
  - unknown:   from the latest confirmed swing low to the latest confirmed swing high
  Premium = above the 50% line (equilibrium), discount = below. (A fixed range from the last swing
  high and low goes stale the moment structure breaks: after a bullish break, price sits above the
  old range high and reads "premium" almost every time, which fought the bias rule.)

Each H4 row is known when that candle closes. `attach_h4_context` hands a lower-timeframe candle
only the H4 values known when it opens, so an M15 candle at 09:00 never sees the 08:00-12:00 H4
candle that is still forming.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.engine.swings import find_swings

CONTEXT_COLUMNS = ["known_at", "h4_bias", "h4_range_high", "h4_range_low", "h4_equilibrium"]


def h4_context(h4: pd.DataFrame, n: int, split: float = 0.5, timeframe_minutes: int = 240) -> pd.DataFrame:
    h4 = h4.reset_index(drop=True)
    swings = find_swings(h4, n, timeframe_minutes)
    close = h4["close"].to_numpy(dtype=float)
    high = h4["high"].to_numpy(dtype=float)
    low = h4["low"].to_numpy(dtype=float)
    by_confirm: dict[int, list] = {}
    for s in swings.itertuples(index=False):
        by_confirm.setdefault(int(s.confirm_idx), []).append(s)

    bias, last_high, last_low = None, None, None          # last_* = [price, still able to break, swing idx]
    out_bias, out_hi, out_lo = [], [], []
    for i in range(len(h4)):
        # swings confirmed at an earlier candle's close are usable from this candle on
        for s in by_confirm.get(i - 1, []):
            if s.side == "high":
                last_high = [float(s.price), True, int(s.idx)]
            else:
                last_low = [float(s.price), True, int(s.idx)]
        if last_high and last_high[1] and close[i] > last_high[0]:
            bias, last_high[1] = "up", False
        if last_low and last_low[1] and close[i] < last_low[0]:
            bias, last_low[1] = "down", False
        out_bias.append(bias)
        if bias == "up" and last_low:                      # protected low -> highest high since
            out_lo.append(last_low[0])
            out_hi.append(float(high[last_low[2]:i + 1].max()))
        elif bias == "down" and last_high:                 # protected high -> lowest low since
            out_hi.append(last_high[0])
            out_lo.append(float(low[last_high[2]:i + 1].min()))
        else:
            out_hi.append(last_high[0] if last_high else np.nan)
            out_lo.append(last_low[0] if last_low else np.nan)

    ctx = pd.DataFrame({
        "known_at": h4["time_utc"] + pd.Timedelta(minutes=timeframe_minutes),
        "h4_bias": pd.Series(out_bias, dtype=object),
        "h4_range_high": out_hi,
        "h4_range_low": out_lo,
    })
    ctx["h4_equilibrium"] = ctx["h4_range_low"] + split * (ctx["h4_range_high"] - ctx["h4_range_low"])
    return ctx[CONTEXT_COLUMNS]


def attach_h4_context(df: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """Add the H4 columns to each lower-timeframe candle, as known at that candle's open."""
    left = df.reset_index(drop=True)
    merged = pd.merge_asof(
        left[["time_utc"]].assign(_row=np.arange(len(left))),
        ctx.sort_values("known_at"), left_on="time_utc", right_on="known_at", direction="backward",
    ).sort_values("_row")
    for col in CONTEXT_COLUMNS[1:]:
        left[col] = merged[col].to_numpy()
    return left


def location(price: float, equilibrium: float) -> str | None:
    """'discount' below the 50% line, 'premium' above it, None when the range is unknown."""
    if equilibrium is None or not np.isfinite(equilibrium):
        return None
    return "discount" if price < equilibrium else "premium"
