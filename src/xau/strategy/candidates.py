"""Which detected setups each strategy variant would take (Master Spec: Strategy A and B rules).

Strategy A (M15): sweep of a recent M15 swing low / equal lows (shorts: highs), MSS with displacement,
sweep and MSS both in London or New York hours, H4 bias in the trade direction, price in discount
for longs (premium for shorts). A1 enters at the MSS close; A2 needs an FVG (limit at its midpoint).

Strategy B (M5): sweep of the Asian range low or previous day low (shorts: high) during London or
New York hours, MSS with displacement leaving an FVG. B1 also needs the H4 bias; B2 does not.

Not applied yet: the high-impact news filter (needs a news calendar) and the stop-distance skip rule
(0.5-3 x ATR), which the backtest applies when it builds the order.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

KILLZONES = ("london", "new_york")
A_KINDS = {"bullish": {"swing_low", "equal_lows"}, "bearish": {"swing_high", "equal_highs"}}
B_KINDS = {"bullish": {"asian_low", "pdl"}, "bearish": {"asian_high", "pdh"}}
VARIANT_TIMEFRAME = {"A1": "M15", "A2": "M15", "B1": "M5", "B2": "M5", "D1": "M15", "D2": "M15", "D3": "M15"}


@dataclass(frozen=True)
class Rules:
    require_location: bool = True          # Strategy A: discount for longs, premium for shorts
    sweep_in_killzone: bool = True         # False: the sweep may come earlier; only the MSS must be in London/NY


SPEC_RULES = Rules()


def _kind_ok(setups: pd.DataFrame, kinds: dict[str, set[str]]) -> pd.Series:
    bull = (setups["direction"] == "bullish") & setups["sweep_kind"].isin(kinds["bullish"])
    bear = (setups["direction"] == "bearish") & setups["sweep_kind"].isin(kinds["bearish"])
    return bull | bear


def _bias_ok(setups: pd.DataFrame) -> pd.Series:
    return (((setups["direction"] == "bullish") & (setups["h4_bias"] == "up"))
            | ((setups["direction"] == "bearish") & (setups["h4_bias"] == "down")))


def _location_ok(setups: pd.DataFrame) -> pd.Series:
    return (((setups["direction"] == "bullish") & (setups["h4_location"] == "discount"))
            | ((setups["direction"] == "bearish") & (setups["h4_location"] == "premium")))


def candidates(setups: pd.DataFrame, variant: str, rules: Rules = SPEC_RULES) -> pd.DataFrame:
    """The setups a variant would take, oldest first."""
    if setups.empty:
        return setups
    ok = setups["status"] == "confirmed"
    if variant in ("A1", "A2"):
        ok &= _kind_ok(setups, A_KINDS)
        ok &= setups["mss_session"].isin(KILLZONES)
        if rules.sweep_in_killzone:
            ok &= setups["sweep_session"].isin(KILLZONES)
        ok &= _bias_ok(setups)
        if rules.require_location:
            ok &= _location_ok(setups)
        if variant == "A2":
            ok &= setups["fvg_mid"].notna()
    elif variant in ("B1", "B2"):
        ok &= _kind_ok(setups, B_KINDS)
        ok &= setups["sweep_session"].isin(KILLZONES) if rules.sweep_in_killzone else setups["mss_session"].isin(KILLZONES)
        ok &= setups["fvg_mid"].notna()
        if variant == "B1":
            ok &= _bias_ok(setups)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return setups[ok]


def breakout_candidates(breakouts: pd.DataFrame, strategy_cfg: dict) -> pd.DataFrame:
    """Strategy D: breakouts in London / New York hours whose candle body (in the break direction)
    is at least `break_body_atr` x ATR. The chase limit is checked again with the real spread when the
    order is built; here the close stands in for the entry."""
    if breakouts.empty:
        return breakouts
    ok = breakouts["session"].isin(KILLZONES)
    ok &= breakouts["body_atr"] >= float(strategy_cfg["break_body_atr"]) - 1e-9
    ok &= breakouts["beyond_atr"] <= float(strategy_cfg.get("max_entry_beyond_atr", 1.0)) + 1e-9
    return breakouts[ok]


def rules_from_config(strategy_cfg: dict) -> Rules:
    """The relaxations a variant's config entry switches on (`require_discount: false`)."""
    return Rules(require_location=bool(strategy_cfg.get("require_discount", True)))


def monthly_counts(rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Candidates per calendar month, including months with none."""
    months = pd.period_range(start.tz_convert(None), end.tz_convert(None), freq="M")
    if rows.empty:
        return pd.Series(0, index=months)
    col = "sweep_time_utc" if "sweep_time_utc" in rows else "time_utc"
    per = pd.to_datetime(rows[col]).dt.tz_convert(None).dt.to_period("M").value_counts()
    return per.reindex(months, fill_value=0)
