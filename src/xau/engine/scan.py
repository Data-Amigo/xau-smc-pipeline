"""One call that runs every detector on a bar frame: ATR, sessions, swings, liquidity pools, sweeps,
MSS with displacement, FVGs and (when H4 bars are given) the H4 bias and premium/discount.

The backtest and the forward test both call this, so they see the market through identical rules.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from xau.engine.bias import attach_h4_context, h4_context, location
from xau.engine.breakouts import find_breakouts
from xau.engine.fvg import find_fvgs
from xau.engine.indicators import atr, previous_value
from xau.engine.liquidity import build_pools
from xau.engine.sessions import session_labels, to_eat
from xau.engine.structure import confirm_setups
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
    fvgs: pd.DataFrame
    setups: pd.DataFrame      # one row per sweep: MSS, displacement, FVG, H4 context, status
    breakouts: pd.DataFrame   # Strategy D: candles closing through liquidity, with every recorded field


def scan(bars: pd.DataFrame, timeframe: str, cfg: StrategyConfig, h4: pd.DataFrame | None = None,
         invalidation_buffer_atr: float | None = None) -> ScanResult:
    """invalidation_buffer_atr: override the config value (used by `xau funnel` to compare rules)."""
    d = cfg.definitions
    tf_min = TIMEFRAME_MINUTES[timeframe]
    df = bars.reset_index(drop=True).copy()
    df["atr"] = atr(df, d.atr_period)
    df["session"] = session_labels(df["time_utc"], cfg.sessions)
    if h4 is not None and not h4.empty:
        df = attach_h4_context(df, h4_context(h4, d.swing_n["H4"], d.premium_discount_split))

    swings = find_swings(df, d.swing_n[timeframe], tf_min)
    pools = build_pools(df, swings, df["atr"].to_numpy(dtype=float), tolerance_atr=d.equal_level_tolerance_atr,
                        lookback_bars=d.pool_lookback_bars, asian_window=cfg.sessions.asian_range,
                        timeframe_minutes=tf_min, round_step=d.round_number_step,
                        round_rearm=d.round_number_rearm_candles)
    atr_prev = previous_value(df["atr"])
    sweeps, resolved = resolve_pools(df, pools, atr_prev, sweep_min_atr=d.sweep_min_atr,
                                     sweep_max_atr=d.sweep_max_atr, timeframe_minutes=tf_min)
    if not sweeps.empty:
        sweeps["session"] = df["session"].iloc[sweeps["idx"]].to_numpy()
        sweeps["time_eat"] = to_eat(sweeps["time_utc"])
    else:
        sweeps["session"] = pd.Series(dtype="object")
        sweeps["time_eat"] = pd.Series(dtype="datetime64[ns, Africa/Nairobi]")
    fvgs = find_fvgs(df, atr_prev, d.fvg_min_atr)
    setups = confirm_setups(df, sweeps, swings, fvgs, atr_prev, window=d.mss_window_candles,
                            displacement_body_atr=d.displacement_body_atr, timeframe_minutes=tf_min,
                            invalidation_buffer_atr=d.invalidation_buffer_atr if invalidation_buffer_atr is None
                            else invalidation_buffer_atr)
    setups = _with_context(setups, sweeps, df)
    breakouts = find_breakouts(df, resolved, atr_prev)
    return ScanResult(timeframe, df, swings, resolved, sweeps, fvgs, setups, breakouts)


def _with_context(setups: pd.DataFrame, sweeps: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Add the sweep's own facts, sessions and (if present) the H4 context at the MSS candle."""
    if setups.empty:
        return setups
    sw = sweeps.loc[setups["sweep_id"]].reset_index(drop=True)
    out = pd.concat([sw[["kind", "level", "origin_time", "idx", "time_utc", "time_eat", "extreme", "close", "depth_atr",
                         "atr_ref", "session"]].add_prefix("sweep_"), setups.reset_index(drop=True)], axis=1)
    has_mss = out["mss_idx"].notna()
    mss_rows = out.loc[has_mss, "mss_idx"].astype(int)
    out["mss_session"] = None
    out.loc[has_mss, "mss_session"] = df["session"].iloc[mss_rows].to_numpy()
    mss_time = pd.Series(pd.NaT, index=out.index, dtype=df["time_utc"].dtype)
    mss_time[has_mss] = df["time_utc"].iloc[mss_rows].to_numpy()
    out["mss_time_eat"] = to_eat(mss_time)
    if "h4_bias" in df.columns:
        at = out["mss_idx"].fillna(out["sweep_idx"]).astype(int)
        for col in ("h4_bias", "h4_equilibrium"):
            out[col] = df[col].iloc[at].to_numpy()
        price = out["mss_close"].fillna(out["sweep_close"])
        out["h4_location"] = [location(p, e) for p, e in zip(price, out["h4_equilibrium"], strict=True)]
    return out
