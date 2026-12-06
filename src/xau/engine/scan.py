"""One call that runs the detectors built so far on a bar frame (M2: basics, swings, sweeps).

The backtest and the forward test both call this, so they see the market through identical rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xau.engine.indicators import atr, previous_value
from xau.engine.liquidity import build_pools
from xau.engine.sessions import session_labels, to_eat
from xau.engine.sweeps import resolve_pools
from xau.engine.swings import find_swings
from xau.settings import TIMEFRAME_MINUTES, StrategyConfig


@dataclass
class ScanResult:
    timeframe: str
    bars: pd.DataFrame        # input bars + atr + session
    swings: pd.DataFrame
    pools: pd.DataFrame       # with outcome and decided_idx
    sweeps: pd.DataFrame      # with session and time_eat


def scan(bars: pd.DataFrame, timeframe: str, cfg: StrategyConfig) -> ScanResult:
    d = cfg.definitions
    tf_min = TIMEFRAME_MINUTES[timeframe]
    df = bars.reset_index(drop=True).copy()
    df["atr"] = atr(df, d.atr_period)
    df["session"] = session_labels(df["time_utc"], cfg.sessions)

    swings = find_swings(df, d.swing_n[timeframe], tf_min)
    pools = build_pools(df, swings, df["atr"].to_numpy(dtype=float), tolerance_atr=d.equal_level_tolerance_atr,
                        lookback_bars=d.pool_lookback_bars, asian_window=cfg.sessions.asian_range,
                        timeframe_minutes=tf_min)
    sweeps, resolved = resolve_pools(df, pools, previous_value(df["atr"]), sweep_min_atr=d.sweep_min_atr,
                                     sweep_max_atr=d.sweep_max_atr, timeframe_minutes=tf_min)
    if not sweeps.empty:
        sweeps["session"] = df["session"].iloc[sweeps["idx"]].to_numpy()
        sweeps["time_eat"] = to_eat(sweeps["time_utc"])
    else:
        sweeps["session"] = pd.Series(dtype="object")
        sweeps["time_eat"] = pd.Series(dtype="datetime64[ns, Africa/Nairobi]")
    return ScanResult(timeframe, df, swings, resolved, sweeps)
