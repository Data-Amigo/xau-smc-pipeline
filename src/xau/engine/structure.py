"""From sweep to confirmed setup: market structure shift (MSS), displacement and the FVG it leaves.

For a bullish setup (a low was swept; bearish mirrors every step):
1. MSS level = the most recent swing high already confirmed when the sweep candle closed.
2. Within `mss_window_candles` candles after the sweep, the first candle that closes above that
   level is the MSS candle.
3. If, before that, any candle trades below the sweep's wick (by more than `invalidation_buffer_atr`
   x ATR; 0 = any new low), the setup is invalidated: the swept low was not the low.
4. Displacement: at least one bullish candle from the one after the sweep up to the MSS candle has
   a body of at least `displacement_body_atr` x ATR (ATR before that candle).
5. FVG: the most recent bullish FVG inside the move, from the sweep candle (candle 1 at the earliest)
   to one candle after the MSS (candle 3 at the latest), since the MSS candle itself often leaves it.

Every setup row keeps the reason it stopped, so nothing is silently dropped:
status = confirmed | no_structure | no_mss | invalidated | no_displacement | pending (the data ends
before the MSS window does). `final_idx` is the candle whose close makes the row final; the backtest
may act on a row only after that candle (for confirmed rows: the candle after the MSS, when the FVG
window closes; A1 itself can act at the MSS close because it needs no FVG).
`fvg_*` columns are filled for confirmed setups that left an FVG (A1 needs none; A2 and B do).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SETUP_COLUMNS = [
    "sweep_id", "direction", "status", "final_idx", "mss_level", "mss_swing_idx", "mss_idx", "mss_close", "mss_known_at",
    "disp_idx", "disp_body_atr", "fvg_low", "fvg_high", "fvg_mid", "fvg_known_idx", "fvg_count",
]


class _SwingLookup:
    """Most recent swing on a side confirmed by a given candle, in O(log n). Every swing is confirmed
    exactly N candles after it forms, so the latest-confirmed swing is also the latest-formed one."""

    def __init__(self, swings: pd.DataFrame):
        self.by_side = {}
        for side in ("high", "low"):
            sd = swings[swings["side"] == side].sort_values("confirm_idx", kind="stable")
            self.by_side[side] = (sd["confirm_idx"].to_numpy(), sd["price"].to_numpy(dtype=float),
                                  sd["idx"].to_numpy())

    def last(self, side: str, by_idx: int) -> tuple[float, int] | None:
        conf, price, idx = self.by_side[side]
        k = int(np.searchsorted(conf, by_idx, side="right")) - 1
        return None if k < 0 else (float(price[k]), int(idx[k]))


class _FvgLookup:
    """FVGs of one direction whose candle 2 lies in a given range of candles."""

    def __init__(self, fvgs: pd.DataFrame):
        self.by_dir = {}
        for d in ("bullish", "bearish"):
            fd = fvgs[fvgs["direction"] == d].sort_values("mid_idx", kind="stable").reset_index(drop=True)
            self.by_dir[d] = (fd["mid_idx"].to_numpy(), fd)

    def in_range(self, direction: str, first_mid: int, last_mid: int) -> tuple[pd.Series | None, int]:
        mids, fd = self.by_dir[direction]
        lo = int(np.searchsorted(mids, first_mid, side="left"))
        hi = int(np.searchsorted(mids, last_mid, side="right"))
        return (fd.iloc[hi - 1] if hi > lo else None), max(hi - lo, 0)


def confirm_setups(df: pd.DataFrame, sweeps: pd.DataFrame, swings: pd.DataFrame, fvgs: pd.DataFrame,
                   atr_prev: np.ndarray, *, window: int, displacement_body_atr: float,
                   timeframe_minutes: int, invalidation_buffer_atr: float = 0.0) -> pd.DataFrame:
    """One row per sweep with how far it got towards a confirmed setup."""
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    times = df["time_utc"].reset_index(drop=True)
    n = len(df)
    tf = pd.Timedelta(minutes=timeframe_minutes)

    swing_lookup, fvg_lookup = _SwingLookup(swings), _FvgLookup(fvgs)
    rows = []
    for sweep_id, direction, idx, extreme, ruler in zip(sweeps.index, sweeps["direction"], sweeps["idx"],
                                                        sweeps["extreme"], sweeps["atr_ref"], strict=True):
        bull = direction == "bullish"
        i = int(idx)
        limit = extreme - invalidation_buffer_atr * ruler if bull else extreme + invalidation_buffer_atr * ruler
        row = dict.fromkeys(SETUP_COLUMNS)
        row.update(sweep_id=sweep_id, direction=direction, fvg_count=0)
        opposite = swing_lookup.last("high" if bull else "low", i)
        if opposite is None:
            rows.append({**row, "status": "no_structure", "final_idx": i})
            continue
        level, swing_idx = opposite
        row.update(mss_level=level, mss_swing_idx=swing_idx)

        status, mss, final = ("no_mss", None, i + window) if i + window <= n - 1 else ("pending", None, None)
        for j in range(i + 1, min(i + window, n - 1) + 1):
            if (bull and lo[j] < limit) or (not bull and h[j] > limit):
                status, final = "invalidated", j            # new extreme first (or in the same candle)
                break
            if (bull and c[j] > level) or (not bull and c[j] < level):
                mss = j
                break
        if mss is None:
            rows.append({**row, "status": status, "final_idx": final})
            continue
        row.update(mss_idx=mss, mss_close=c[mss], mss_known_at=times.iloc[mss] + tf)

        k = np.arange(i + 1, mss + 1)
        body = (c[k] - o[k]) if bull else (o[k] - c[k])
        with np.errstate(invalid="ignore"):
            body_atr = body / atr_prev[k]
        strong = np.nan_to_num(body_atr, nan=-np.inf) >= displacement_body_atr - 1e-9
        if not strong.any():
            rows.append({**row, "status": "no_displacement", "final_idx": mss,
                         "disp_body_atr": float(np.nanmax(body_atr)) if np.isfinite(body_atr).any() else None})
            continue
        best = int(np.nanargmax(np.where(strong, body_atr, -np.inf)))
        row.update(status="confirmed", final_idx=mss + 1, disp_idx=int(k[best]), disp_body_atr=float(body_atr[best]))

        # candle 1 no earlier than the sweep (candle 2 >= i + 1); candle 3 no later than mss + 1
        last, count = fvg_lookup.in_range(direction, i + 1, mss)
        if last is not None:
            row.update(fvg_low=last["low"], fvg_high=last["high"], fvg_mid=last["mid"],
                       fvg_known_idx=int(last["known_idx"]), fvg_count=count)
        rows.append(row)
    return pd.DataFrame(rows, columns=SETUP_COLUMNS)
