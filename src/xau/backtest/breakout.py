"""Strategy D ("break and continue") trades, with everything recorded.

Order (decided 2026-12-06, before any results):
* Entry: market order at the open of the candle after the breakout candle (buys pay the spread).
* Chase limit: skipped if the planned entry (breakout close, plus spread for buys) is more than
  `max_entry_beyond_atr` x ATR past the level.
* Stop: beyond the level, back on the other side, by stop_buffer_atr x ATR plus spread; never
  closer than min_stop_atr x ATR to the entry (a barely-closed break would otherwise put the stop
  inside normal noise). Skipped if over max_stop_atr x ATR.
* Target: target_r x risk. Time exit: at market at the end of the trading day's New York window
  (the cascade effect is significant for hours, not days).
* Risk limits: the shared RiskBook (one position, 2 a day, -2R daily stop).

Recorded on every row: the breakout's own fields (level kinds, body, how far it closed beyond the
level, session, hour, weekday, H4 bias / location / alignment) plus planned entry, actual entry,
entry slippage, entry distance past the level, stop and target distance in ATR, bars held, whether
price came back to the level before the exit (retest: known only after the trade, a diagnostic
for a future retest entry, never a filter), cost of the trade in R (spread + both slippages over the
risk), MAE / MFE.
"""

from __future__ import annotations

import pandas as pd

from xau.backtest.simulate import TRADE_COLUMNS, Market, RiskBook, run_position
from xau.settings import StrategyConfig

BREAKOUT_TRADE_EXTRAS = [
    "level", "level_kinds", "level_group", "n_levels", "body_atr", "range_atr", "beyond_atr", "session",
    "hour_utc", "weekday", "h4_aligned", "planned_entry", "entry_slippage", "entry_beyond_atr", "target_atr",
    "bars_held", "retested", "cost_r", "time_exit_time",
]


def simulate_breakouts(m: Market, cands: pd.DataFrame, variant: str, cfg: StrategyConfig, strategy_cfg: dict,
                       time_exit_idx) -> pd.DataFrame:
    st = cfg.stops_targets
    slip = cfg.costs.slippage_usd
    max_beyond = float(strategy_cfg.get("max_entry_beyond_atr", 1.0))
    n = len(m)
    book = RiskBook(m, cfg)
    rows: list[dict] = []
    for cand in cands.sort_values("idx", kind="stable").itertuples(index=False):
        d = int(cand.idx)
        long = cand.direction == "bullish"
        level = float(cand.level)
        row = dict.fromkeys(TRADE_COLUMNS + BREAKOUT_TRADE_EXTRAS)
        row.update(
            variant=variant, direction="long" if long else "short", decision_idx=d, decision_time=m.times.iloc[d],
            sweep_time_utc=cand.time_utc, sweep_kind=cand.level_kinds, sweep_level=level,
            h4_location=cand.h4_location, h4_bias=cand.h4_bias, level=level, level_kinds=cand.level_kinds,
            level_group=cand.level_group, n_levels=cand.n_levels, body_atr=cand.body_atr, range_atr=cand.range_atr,
            beyond_atr=cand.beyond_atr, session=cand.session, hour_utc=cand.hour_utc, weekday=cand.weekday,
            h4_aligned=cand.h4_aligned,
        )

        def skip(reason: str, _row=row) -> None:
            _row.update(status="skipped", reason=reason)
            rows.append(_row)

        if d >= n - 1:
            skip("no_data_after_signal")
            continue
        blocked = book.blocked(d)
        if blocked:
            skip(blocked)
            continue
        atr = m.atr[d]
        planned = m.c[d] + (m.spread[d] if long else 0.0)
        row["planned_entry"] = planned
        if ((planned - level) if long else (level - planned)) > max_beyond * atr:
            skip("chased_too_far")
            continue
        beyond_stop = level - st.stop_buffer_atr * atr - m.spread[d] if long else \
            level + st.stop_buffer_atr * atr + m.spread[d]
        floor_stop = planned - st.min_stop_atr * atr if long else planned + st.min_stop_atr * atr
        stop = min(beyond_stop, floor_stop) if long else max(beyond_stop, floor_stop)
        e = d + 1
        t_exit = int(time_exit_idx[d])
        if t_exit <= e:
            skip("session_over")
            continue
        entry = (m.o[e] + m.spread[e] + slip) if long else (m.o[e] - slip)
        risk = (entry - stop) if long else (stop - entry)
        if risk <= 0:
            skip("gap_through_stop")
            continue
        if risk > st.max_stop_atr * atr:
            skip("stop_too_wide")
            continue
        target = entry + st.target_r * risk if long else entry - st.target_r * risk
        ex = run_position(m, long, e, entry, stop, target, slip, target_on_entry_bar=True, time_exit_idx=t_exit)
        outcome = ((ex.price - entry) if long else (entry - ex.price)) / risk
        book.record(d, ex.idx, outcome)
        seg_lo, seg_hi = m.lo[e:ex.idx + 1], m.h[e:ex.idx + 1]
        retested = bool((seg_lo <= level).any()) if long else bool((seg_hi + m.spread[e:ex.idx + 1] >= level).any())
        row.update(
            status="taken", entry_idx=e, entry_time=m.times.iloc[e], entry=entry, stop=stop, target=target, risk=risk,
            risk_atr=risk / atr, exit_idx=ex.idx, exit_time=m.times.iloc[ex.idx], exit=ex.price,
            exit_reason=ex.reason, outcome_r=outcome, mae_r=ex.mae_r, mfe_r=ex.mfe_r,
            entry_slippage=(entry - planned) if long else (planned - entry),
            entry_beyond_atr=((entry - level) if long else (level - entry)) / atr,
            target_atr=st.target_r * risk / atr, bars_held=ex.idx - e, retested=retested,
            cost_r=(m.spread[e] + 2 * slip) / risk,
            time_exit_time=m.times.iloc[t_exit] if t_exit < n else None,
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=TRADE_COLUMNS + BREAKOUT_TRADE_EXTRAS)
