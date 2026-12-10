"""Signal study: does a signal predict direction, before any stop, target or entry rule?

For every signal, measured from the signal candle's close (no costs, no stop):
* move_h  : price change in the signal's direction after h minutes, in ATR at the signal
* mfe_h   : furthest move in the signal's favour within h minutes (ATR)
* mae_h   : furthest move against it within h minutes (ATR)
and the same up to the end of the trading day's New York window ("session end").

The same is measured for random candles in the same sessions with a random direction: the
benchmark. A signal with no edge looks like random: average move about 0, edge ratio about 1.

Edge ratio = average MFE / average MAE (Curtis Faith, Way of the Turtle): above 1 means price
travels further for the signal than against it. Everything is in ATR so quiet and wild years compare.

Stops and targets are chosen later from the excursions of ALL signals (winners and losers
together), never from the winners alone: at entry nobody knows which trades will win.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS_MIN = (15, 30, 60, 120, 240)
SESSION_END = "session_end"


def _paths(o_close: np.ndarray, high: np.ndarray, low: np.ndarray, idx: np.ndarray, direction: np.ndarray,
           atr: np.ndarray, bars: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """move / mfe / mae (ATR) after `bars` candles for each signal (NaN when the data ends first)."""
    n = len(o_close)
    move = np.full(len(idx), np.nan)
    mfe = np.full(len(idx), np.nan)
    mae = np.full(len(idx), np.nan)
    ok = idx + bars < n
    i = idx[ok]
    ref = o_close[i]
    hi = np.full(len(i), -np.inf)
    lo = np.full(len(i), np.inf)
    for j in range(1, bars + 1):
        hi = np.maximum(hi, high[i + j])
        lo = np.minimum(lo, low[i + j])
    d = direction[ok]
    a = atr[i]
    move[ok] = d * (o_close[i + bars] - ref) / a
    mfe[ok] = np.where(d > 0, hi - ref, ref - lo) / a
    mae[ok] = np.where(d > 0, ref - lo, hi - ref) / a
    return move, mfe, mae


def _session_paths(close: np.ndarray, high: np.ndarray, low: np.ndarray, idx: np.ndarray, direction: np.ndarray,
                   atr: np.ndarray, end_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Same, up to the last candle before the session end (variable length per signal)."""
    move, mfe, mae, minutes_bars = (np.full(len(idx), np.nan) for _ in range(4))
    for k, (i, d) in enumerate(zip(idx, direction, strict=True)):
        last = int(end_idx[i]) - 1
        if last <= i or last >= len(close):
            continue
        ref, a = close[i], atr[i]
        hi, lo = high[i + 1:last + 1].max(), low[i + 1:last + 1].min()
        move[k] = d * (close[last] - ref) / a
        mfe[k] = (hi - ref if d > 0 else ref - lo) / a
        mae[k] = (ref - lo if d > 0 else hi - ref) / a
        minutes_bars[k] = last - i
    return move, mfe, mae, minutes_bars


def measure_bars(bars: pd.DataFrame, idx: np.ndarray, direction: np.ndarray, horizons_bars: dict[str, int],
                 end_idx: np.ndarray | None = None, end_label: str = SESSION_END) -> pd.DataFrame:
    """Per-signal moves at fixed horizons given in candles ({"1d": 1, "5d": 5, ...}) and, optionally,
    up to a per-candle end index (e.g. the end of the Asian window)."""
    c = bars["close"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    lo = bars["low"].to_numpy(dtype=float)
    atr = bars["atr"].to_numpy(dtype=float)
    idx = np.asarray(idx, dtype=int)
    direction = np.asarray(direction, dtype=float)
    out = pd.DataFrame({"idx": idx, "dir": direction})
    for label, nb in horizons_bars.items():
        mv, fe, ae = _paths(c, h, lo, idx, direction, atr, nb)
        out[f"move_{label}"], out[f"mfe_{label}"], out[f"mae_{label}"] = mv, fe, ae
    if end_idx is not None:
        mv, fe, ae, _ = _session_paths(c, h, lo, idx, direction, atr, end_idx)
        out[f"move_{end_label}"], out[f"mfe_{end_label}"], out[f"mae_{end_label}"] = mv, fe, ae
    return out


def measure(bars: pd.DataFrame, idx: np.ndarray, direction: np.ndarray, timeframe_minutes: int,
            session_end_idx: np.ndarray) -> pd.DataFrame:
    """Per-signal moves. `direction` is +1 (long) / -1 (short)."""
    c = bars["close"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    lo = bars["low"].to_numpy(dtype=float)
    atr = bars["atr"].to_numpy(dtype=float)
    idx = np.asarray(idx, dtype=int)
    direction = np.asarray(direction, dtype=float)
    out = pd.DataFrame({"idx": idx, "dir": direction})
    for mins in HORIZONS_MIN:
        if mins < timeframe_minutes or mins % timeframe_minutes:
            continue
        mv, fe, ae = _paths(c, h, lo, idx, direction, atr, mins // timeframe_minutes)
        out[f"move_{mins}"], out[f"mfe_{mins}"], out[f"mae_{mins}"] = mv, fe, ae
    mv, fe, ae, nb = _session_paths(c, h, lo, idx, direction, atr, session_end_idx)
    out[f"move_{SESSION_END}"], out[f"mfe_{SESSION_END}"], out[f"mae_{SESSION_END}"] = mv, fe, ae
    out["minutes_to_session_end"] = nb * timeframe_minutes
    return out


def horizons(df: pd.DataFrame) -> list[str]:
    return [c[len("move_"):] for c in df.columns if c.startswith("move_")]


def summarize(moves: pd.DataFrame) -> pd.DataFrame:
    """One row per horizon: n, average move with 95% interval, % positive, MFE, MAE, edge ratio."""
    rows = []
    for hz in horizons(moves):
        mv = moves[f"move_{hz}"].dropna()
        fe, ae = moves[f"mfe_{hz}"].dropna(), moves[f"mae_{hz}"].dropna()
        n = len(mv)
        if n == 0:
            continue
        half = 1.96 * mv.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({
            "horizon": hz, "n": n, "avg_move_atr": mv.mean(), "ci_low": mv.mean() - half, "ci_high": mv.mean() + half,
            "pct_positive": (mv > 0).mean(), "avg_mfe_atr": fe.mean(), "avg_mae_atr": ae.mean(),
            "edge_ratio": fe.mean() / ae.mean() if ae.mean() > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def excursion_percentiles(moves: pd.DataFrame, horizon: str = SESSION_END,
                          q=(0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    """Where adverse and favourable moves of ALL signals end (ATR): the raw material for stops/targets."""
    return pd.DataFrame({
        "percentile": [f"{int(x * 100)}%" for x in q],
        "mae_atr": [moves[f"mae_{horizon}"].quantile(x) for x in q],
        "mfe_atr": [moves[f"mfe_{horizon}"].quantile(x) for x in q],
    })


def random_signals(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, session_end_idx: np.ndarray,
                   size: int = 20_000, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Random London / New York candles in the period, random direction."""
    ok = (bars["session"].isin(["london", "new_york"]) & bars["atr"].notna()
          & (bars["time_utc"] >= start) & (bars["time_utc"] <= end)).to_numpy().copy()
    ok &= session_end_idx > np.arange(len(bars)) + 1
    pool = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(pool, size=min(size, len(pool)), replace=False)) if len(pool) else pool
    return idx, np.where(rng.random(len(idx)) < 0.5, 1.0, -1.0)


def random_bars(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, size: int = 20_000, seed: int = 7,
                mask: np.ndarray | None = None, direction: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random candles in the period (optionally only where `mask`): the benchmark. Direction is random,
    or fixed (+1 / -1) to benchmark a one-sided signal against simply being long / short at any hour,
    which strips out gold's general drift over the period."""
    ok = (bars["atr"].notna() & (bars["time_utc"] >= start) & (bars["time_utc"] <= end)).to_numpy().copy()
    if mask is not None:
        ok &= mask
    pool = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(pool, size=min(size, len(pool)), replace=False)) if len(pool) else pool
    if direction is not None:
        return idx, np.full(len(idx), float(direction))
    return idx, np.where(rng.random(len(idx)) < 0.5, 1.0, -1.0)


def body_bucket(body_atr: pd.Series) -> pd.Series:
    return pd.cut(body_atr, [0.8 - 1e-9, 1.0, 1.2, np.inf], right=False, labels=["0.8-1.0", "1.0-1.2", "1.2+"])


TIME_GROUPS = {"year": "year", "weekday": "weekday", "direction": "direction"}


def add_time_groups(signals: pd.DataFrame) -> pd.DataFrame:
    t = signals["time_utc"]
    return signals.assign(year=t.dt.year, weekday=t.dt.day_name().str[:3])


GROUPS = {
    "body": "break candle body (ATR)",
    "level_group": "level type",
    "session": "session",
    "direction": "direction",
    "h4_aligned": "H4 bias aligned",
}


def breakdowns(signals: pd.DataFrame, moves: pd.DataFrame, horizon_keys: list[str],
               groups: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    """Average move and edge ratio per group at the chosen horizons."""
    groups = GROUPS if groups is None else groups
    joined = pd.concat([signals.reset_index(drop=True), moves.drop(columns=["idx", "dir"]).reset_index(drop=True)],
                       axis=1)
    if "body_atr" in joined:
        joined["body"] = body_bucket(joined["body_atr"]).astype(str)
    out = {}
    for col in groups:
        if col not in joined or joined[col].isna().all():
            continue
        rows = []
        for key, g in joined.groupby(joined[col].astype(str), sort=True):
            row = {col: key, "n": len(g)}
            for hz in horizon_keys:
                mv, fe, ae = g[f"move_{hz}"].dropna(), g[f"mfe_{hz}"].dropna(), g[f"mae_{hz}"].dropna()
                row[f"move_{hz}"] = mv.mean() if len(mv) else np.nan
                row[f"edge_{hz}"] = fe.mean() / ae.mean() if len(ae) and ae.mean() > 0 else np.nan
            rows.append(row)
        out[col] = pd.DataFrame(rows)
    return out


def cost_hurdle_atr(bars: pd.DataFrame, idx: np.ndarray, point: float, spread_usd, slippage_usd: float) -> float:
    """Average round-trip cost (spread + entry and exit slippage) in ATR at the signal."""
    if len(idx) == 0:
        return float("nan")
    if spread_usd == "from_data":
        raw = bars["spread_points"].to_numpy(dtype=float) * point
        fallback = float(np.median(raw[raw > 0])) if (raw > 0).any() else 0.0
        spread = np.where(raw > 0, raw, fallback)[idx]
    else:
        spread = np.full(len(idx), float(spread_usd))
    return float(np.mean((spread + 2 * slippage_usd) / bars["atr"].to_numpy(dtype=float)[idx]))
