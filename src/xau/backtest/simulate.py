"""Turn strategy candidates into simulated trades, measured in R (Master Spec: risk framework).

Prices
* MT5 candles are bid prices. A buy pays the spread: it fills at ask = bid + spread. A sell fills at
  bid. Long stops and targets trigger on the bid; short ones on the ask (bid high/low + spread).
* Spread comes from the data (each candle's own spread) unless `costs.spread_usd` is a number.
  Candles with a recorded spread of 0 (older history) use the median spread instead.
* Slippage (`costs.slippage_usd`) is charged on every market fill: entries and stop exits. Targets
  are limit orders and fill at their price (or better, at the open, if price gaps through).

Orders (decision log 2026-12-03: next-bar-open fills, stop first)
* A1: market order at the open of the candle after the MSS candle.
* A2: limit order at the FVG midpoint, placed when both the MSS and the FVG are known, valid for
  `limit_expiry_candles`. Cancelled if price reaches the target before it fills, or opens beyond the
  stop (a gap over the limit). A candle that runs through the limit to the stop fills and then stops.
* Stop = sweep wick - stop_buffer_atr x ATR - spread (longs; shorts mirror). Skipped if the stop is
  under min_stop_atr or over max_stop_atr x ATR from the entry. Target = entry + target_r x risk.
* If stop and target are both touched in one candle, the stop counts. On the candle a limit order
  fills, the target is not counted (price had to come to the limit first).

Risk limits (applied in R, so every sizing mode sees the same trades)
* One position or pending order at a time; at most max_trades_per_day entries per trading day;
  no new trades on a day once its closed trades total -daily_loss_limit_r.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from xau.engine.sessions import trading_day
from xau.settings import StrategyConfig

TRADE_COLUMNS = [
    "variant", "direction", "status", "reason", "decision_idx", "decision_time", "sweep_time_utc", "sweep_kind",
    "sweep_level", "sweep_extreme", "mss_level", "fvg_low", "fvg_high", "h4_location", "h4_bias",
    "entry_idx", "entry_time", "entry", "stop", "target", "risk", "risk_atr",
    "exit_idx", "exit_time", "exit", "exit_reason", "outcome_r", "mae_r", "mfe_r",
]


@dataclass
class Market:
    """Bar arrays the simulator reads. Built once per timeframe."""

    times: pd.Series
    o: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    spread: np.ndarray       # USD per oz, per candle
    atr: np.ndarray
    day: np.ndarray          # trading day per candle (int days since epoch)

    @classmethod
    def from_bars(cls, bars: pd.DataFrame, cfg: StrategyConfig, point: float) -> Market:
        if cfg.costs.spread_usd == "from_data":
            raw = bars["spread_points"].to_numpy(dtype=float) * point
            positive = raw[raw > 0]
            fallback = float(np.median(positive)) if positive.size else 0.0
            spread = np.where(raw > 0, raw, fallback)
        else:
            spread = np.full(len(bars), float(cfg.costs.spread_usd))
        days = trading_day(bars["time_utc"].reset_index(drop=True))
        return cls(
            times=bars["time_utc"].reset_index(drop=True),
            o=bars["open"].to_numpy(dtype=float), h=bars["high"].to_numpy(dtype=float),
            lo=bars["low"].to_numpy(dtype=float), c=bars["close"].to_numpy(dtype=float),
            spread=spread, atr=bars["atr"].to_numpy(dtype=float),
            day=(days.dt.tz_convert(None).to_numpy().astype("datetime64[D]").astype(np.int64)),
        )

    def __len__(self) -> int:
        return len(self.o)


@dataclass
class Exit:
    idx: int
    price: float
    reason: str
    mae_r: float
    mfe_r: float


def run_position(m: Market, long: bool, entry_idx: int, entry: float, stop: float, target: float,
                 slippage: float, target_on_entry_bar: bool = True, chunk: int = 400,
                 time_exit_idx: int | None = None) -> Exit:
    """Walk forward from the entry candle until the stop or the target is hit (stop first).
    With `time_exit_idx`, a position still open is closed at market at the open of that candle."""
    n = len(m) if time_exit_idx is None else min(len(m), int(time_exit_idx))
    risk = abs(entry - stop)
    start = entry_idx
    worst, best = 0.0, 0.0
    while start < n:
        end = min(n, start + chunk)
        lo, hi, op, sp = m.lo[start:end], m.h[start:end], m.o[start:end], m.spread[start:end]
        if long:
            stop_hit, tgt_hit = lo <= stop, hi >= target
        else:
            stop_hit, tgt_hit = hi + sp >= stop, lo + sp <= target
        if start == entry_idx and not target_on_entry_bar:
            tgt_hit = tgt_hit.copy()
            tgt_hit[0] = False
        hit = stop_hit | tgt_hit
        k = int(np.argmax(hit)) if hit.any() else None
        last = (k if k is not None else end - start - 1) + 1
        if long:
            worst = max(worst, entry - lo[:last].min())
            best = max(best, hi[:last].max() - entry)
        else:
            worst = max(worst, (hi[:last] + sp[:last]).max() - entry)
            best = max(best, entry - (lo[:last] + sp[:last]).min())
        if k is not None:
            i = start + k
            gap_ok = i > entry_idx                    # the entry candle's open is the entry itself
            if stop_hit[k]:
                if long:
                    px = (op[k] if gap_ok and op[k] < stop else stop) - slippage
                else:
                    ask_open = op[k] + sp[k]
                    px = (ask_open if gap_ok and ask_open > stop else stop) + slippage
                reason = "stop"
            else:
                if long:
                    px = op[k] if gap_ok and op[k] > target else target
                else:
                    ask_open = op[k] + sp[k]
                    px = ask_open if gap_ok and ask_open < target else target
                reason = "target"
            return Exit(i, px, reason, -worst / risk, best / risk)
        start = end
    if time_exit_idx is not None and time_exit_idx < len(m):
        i = int(time_exit_idx)
        px = (m.o[i] - slippage) if long else (m.o[i] + m.spread[i] + slippage)
        return Exit(i, px, "time", -worst / risk, best / risk)
    i = len(m) - 1
    px = m.c[i] if long else m.c[i] + m.spread[i]
    return Exit(i, px, "open_at_end", -worst / risk, best / risk)


class RiskBook:
    """The risk limits, shared by every strategy: one position or pending order at a time, at most
    `max_trades_per_day` entries per trading day, no new trades once the day's closed trades total
    -`daily_loss_limit_r`."""

    def __init__(self, m: Market, cfg: StrategyConfig):
        self.m, self.lim = m, cfg.risk_limits
        self.busy_until = -1
        self.entries: dict[int, int] = {}
        self.closed: list[tuple[int, int, float]] = []      # (exit_idx, trading day of exit, outcome_r)

    def blocked(self, d: int) -> str | None:
        if d < self.busy_until:
            return "position_open"
        today = int(self.m.day[d])
        if self.entries.get(today, 0) >= self.lim.max_trades_per_day:
            return "max_trades_per_day"
        if sum(r for (xi, xd, r) in self.closed if xd == today and xi <= d) <= -self.lim.daily_loss_limit_r:
            return "daily_loss_limit"
        return None

    def block_until(self, idx: int) -> None:
        self.busy_until = idx

    def record(self, d: int, exit_idx: int, outcome_r: float) -> None:
        today = int(self.m.day[d])
        self.entries[today] = self.entries.get(today, 0) + 1
        self.busy_until = exit_idx
        self.closed.append((exit_idx, int(self.m.day[exit_idx]), outcome_r))


def _stop_price(long: bool, extreme: float, atr: float, spread: float, buffer_atr: float) -> float:
    return extreme - buffer_atr * atr - spread if long else extreme + buffer_atr * atr + spread


def _decision_idx(row: pd.Series, variant: str) -> int:
    mss = int(row["mss_idx"])
    if variant == "A2" or variant.startswith("B"):
        return max(mss, int(row["fvg_known_idx"]))
    return mss


def simulate_variant(m: Market, cands: pd.DataFrame, variant: str, cfg: StrategyConfig,
                     strategy_cfg: dict) -> pd.DataFrame:
    """One row per candidate: taken trades with their result, and skipped / cancelled ones with why."""
    st = cfg.stops_targets
    slip = cfg.costs.slippage_usd
    use_limit = strategy_cfg.get("entry") == "fvg_mid"
    expiry = int(strategy_cfg.get("limit_expiry_candles", 6))
    n = len(m)

    rows: list[dict] = []
    book = RiskBook(m, cfg)

    order = cands.assign(_d=[_decision_idx(r, variant) for _, r in cands.iterrows()]).sort_values("_d", kind="stable")
    for _, cand in order.iterrows():
        d = int(cand["_d"])
        long = cand["direction"] == "bullish"
        row = dict.fromkeys(TRADE_COLUMNS)
        row.update(variant=variant, direction="long" if long else "short", decision_idx=d,
                   decision_time=m.times.iloc[d], sweep_time_utc=cand["sweep_time_utc"], sweep_kind=cand["sweep_kind"],
                   sweep_level=cand["sweep_level"], sweep_extreme=cand["sweep_extreme"], mss_level=cand["mss_level"],
                   fvg_low=cand.get("fvg_low"), fvg_high=cand.get("fvg_high"),
                   h4_location=cand.get("h4_location"), h4_bias=cand.get("h4_bias"))

        def skip(reason: str, status: str = "skipped", _row=row) -> None:
            _row.update(status=status, reason=reason)
            rows.append(_row)

        if d >= n - 1:
            skip("no_data_after_signal")
            continue
        blocked = book.blocked(d)
        if blocked:
            skip(blocked)
            continue

        atr = m.atr[d]
        stop = _stop_price(long, float(cand["sweep_extreme"]), atr, m.spread[d], st.stop_buffer_atr)

        if not use_limit:                                   # A1: market at next open
            est = float(cand["mss_close"]) + (m.spread[d] if long else 0.0)
            est_risk = (est - stop) if long else (stop - est)
            if est_risk < st.min_stop_atr * atr:
                skip("stop_too_tight")
                continue
            if est_risk > st.max_stop_atr * atr:
                skip("stop_too_wide")
                continue
            e = d + 1
            entry = (m.o[e] + m.spread[e] + slip) if long else (m.o[e] - slip)
            risk = (entry - stop) if long else (stop - entry)
            if risk <= 0:
                skip("gap_through_stop")
                continue
            target = entry + st.target_r * risk if long else entry - st.target_r * risk
            ex = run_position(m, long, e, entry, stop, target, slip, target_on_entry_bar=True)
        else:                                               # A2: limit at FVG midpoint
            limit = float(cand["fvg_mid"])
            risk = (limit - stop) if long else (stop - limit)
            if risk < st.min_stop_atr * atr:
                skip("stop_too_tight")
                continue
            if risk > st.max_stop_atr * atr:
                skip("stop_too_wide")
                continue
            target = limit + st.target_r * risk if long else limit - st.target_r * risk
            e, entry, cancel, cancel_idx = None, None, "expired", min(d + expiry, n - 1)
            for j in range(d + 1, min(d + expiry, n - 1) + 1):
                # price opening beyond the stop jumped over the limit: the setup is gone, no fill
                if (long and m.o[j] + m.spread[j] <= stop) or (not long and m.o[j] + m.spread[j] >= stop):
                    cancel, cancel_idx = "gap_through_stop", j
                    break
                if long and m.lo[j] + m.spread[j] <= limit:
                    e, entry = j, min(limit, m.o[j] + m.spread[j])
                    break
                if not long and m.h[j] >= limit:
                    e, entry = j, max(limit, m.o[j])
                    break
                if (long and m.h[j] >= target) or (not long and m.lo[j] + m.spread[j] <= target):
                    cancel, cancel_idx = "target_before_fill", j
                    break
            if e is None:
                book.block_until(cancel_idx)
                row.update(entry=limit, stop=stop, target=target, risk=risk, risk_atr=risk / atr)
                skip(cancel, status="cancelled")
                continue
            ex = run_position(m, long, e, entry, stop, target, slip, target_on_entry_bar=False)
            # R is measured against the planned risk the position was sized for
            entry_for_r = limit
            risk = (entry_for_r - stop) if long else (stop - entry_for_r)

        outcome = ((ex.price - entry) if long else (entry - ex.price)) / risk
        book.record(d, ex.idx, outcome)
        row.update(status="taken", reason=None, entry_idx=e, entry_time=m.times.iloc[e], entry=entry, stop=stop,
                   target=target, risk=risk, risk_atr=risk / atr, exit_idx=ex.idx, exit_time=m.times.iloc[ex.idx],
                   exit=ex.price, exit_reason=ex.reason, outcome_r=outcome, mae_r=ex.mae_r, mfe_r=ex.mfe_r)
        rows.append(row)
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)
