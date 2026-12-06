"""Random-entry baseline (Master Spec: testing protocol).

Each run takes as many trades as the strategy did, at random London/New York candles in the same
period, in a random direction, with the same stop-distance mix (drawn from the strategy's own stops
in ATR), the same 2R target, costs and market fill at the next open. If the strategy's expectancy is
not better than most random runs, its rules add nothing over chance plus the trade structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xau.backtest.simulate import Market, run_position


def random_baseline(m: Market, eligible_idx: np.ndarray, n_trades: int, risk_atr: np.ndarray, target_r: float,
                    slippage: float, runs: int, seed: int = 42, time_exit_idx: np.ndarray | None = None) -> np.ndarray:
    """Expectancy (R) of each random run. With `time_exit_idx`, random trades get the same
    end-of-session exit as the strategy."""
    if n_trades == 0 or len(eligible_idx) == 0 or len(risk_atr) == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    out = np.empty(runs)
    n = len(m)
    for k in range(runs):
        picks = np.sort(rng.choice(eligible_idx[eligible_idx < n - 1], size=n_trades, replace=True))
        longs = rng.random(n_trades) < 0.5
        dists = rng.choice(risk_atr, size=n_trades, replace=True)
        rs = np.empty(n_trades)
        for t, (d, long, dist_atr) in enumerate(zip(picks, longs, dists, strict=True)):
            e = d + 1
            entry = m.o[e] + m.spread[e] + slippage if long else m.o[e] - slippage
            dist = dist_atr * m.atr[d]
            stop = entry - dist if long else entry + dist
            target = entry + target_r * dist if long else entry - target_r * dist
            t_exit = int(time_exit_idx[d]) if time_exit_idx is not None else None
            ex = run_position(m, bool(long), e, entry, stop, target, slippage, chunk=200, time_exit_idx=t_exit)
            rs[t] = ((ex.price - entry) if long else (entry - ex.price)) / dist
        out[k] = rs.mean()
    return out


def percentile_of(value: float, distribution: np.ndarray) -> float | None:
    """Share of random runs (in %) the strategy beats."""
    if distribution.size == 0 or value is None:
        return None
    return round(float((distribution < value).mean() * 100), 1)


def eligible_candles(bars: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                     time_exit_idx: np.ndarray | None = None) -> np.ndarray:
    """London / New York candles inside the period with a valid ATR (and, with a time exit, at
    least one candle left before it)."""
    ok = (bars["session"].isin(["london", "new_york"]) & bars["atr"].notna()
          & (bars["time_utc"] >= start) & (bars["time_utc"] <= end)).to_numpy().copy()
    if time_exit_idx is not None:
        ok &= time_exit_idx > np.arange(len(bars)) + 1
    return np.flatnonzero(ok)
