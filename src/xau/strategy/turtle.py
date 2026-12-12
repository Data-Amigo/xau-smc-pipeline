"""Strategy T: the Turtle system on gold (rulebook agreed 2026-12-10, spec doc section "Strategy T").

Daily rules from The Original Turtle Trading Rules (Curtis Faith), traded on the hour path:
* N = (19 x previous N + true range) / 20, seeded with a 20-day simple average of true range.
* System 1: 20-day breakout, skipped when the previous 20-day breakout would have won; 55-day failsafe;
  exit at a 10-day low (long) / high (short).
* System 2: 55-day breakout, every signal; exit at a 20-day low / high.
* Units: 1% of sizing equity / (N x 100 oz per lot), added every 1/2 N up to 4; stop 2N from the
  latest Unit.

Prices are bid candles; buys pay the ask (bid + that hour's spread). Everything daily (N, channels,
Unit size) uses completed days only. See section 0 of the rulebook for the ordering inside an hour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from xau.engine.sessions import trading_day

SYSTEMS = ("S1", "S2")


@dataclass(frozen=True)
class TurtleParams:
    system: str = "S1"                 # "S1" (20/10 with skip rule + 55 failsafe) or "S2" (55/20)
    start_equity: float = 10_000.0
    risk_fraction: float = 0.01        # 1 N = 1% of sizing equity
    stop_n: float = 2.0
    add_every_n: float = 0.5
    max_units: int = 4
    contract_oz: float = 100.0
    lot_step: float = 0.01
    min_lot: float = 0.01
    point: float = 0.001
    slippage_usd: float = 0.10
    swap_long_points: float = 0.0
    swap_short_points: float = 0.0

    @property
    def entry_days(self) -> int:
        return 20 if self.system == "S1" else 55

    @property
    def exit_days(self) -> int:
        return 10 if self.system == "S1" else 20


# --------------------------------------------------------------------------- daily inputs
def turtle_n(daily: pd.DataFrame, period: int = 20) -> pd.Series:
    h, lo, c = daily["high"], daily["low"], daily["close"]
    pc = c.shift(1)
    tr = pd.concat([h - lo, (h - pc).abs(), (pc - lo).abs()], axis=1).max(axis=1)
    tr.iloc[0] = h.iloc[0] - lo.iloc[0]
    n = np.full(len(tr), np.nan)
    if len(tr) >= period:
        n[period - 1] = tr.iloc[:period].mean()                # seed: 20-day simple average
        for i in range(period, len(tr)):
            n[i] = ((period - 1) * n[i - 1] + tr.iloc[i]) / period   # (19 x PDN + TR) / 20
    return pd.Series(n, index=daily.index)


def daily_levels(daily: pd.DataFrame) -> pd.DataFrame:
    """Per trading day: levels from COMPLETED days only (shifted by one), and the previous day's N."""
    d = daily.reset_index(drop=True).copy()
    d["n"] = turtle_n(d)
    out = pd.DataFrame({"day": d["time_utc"]})
    out["n_prev"] = d["n"].shift(1)
    for k in (10, 20, 55):
        out[f"hi{k}"] = d["high"].shift(1).rolling(k, min_periods=k).max()
        out[f"lo{k}"] = d["low"].shift(1).rolling(k, min_periods=k).min()
    out["close"] = d["close"]
    return out


def nights_between(entry: pd.Timestamp, exit_: pd.Timestamp) -> int:
    """New York 17:00 rollovers held, Monday-Friday, Wednesday counted three times."""
    a, b = entry.tz_convert("America/New_York"), exit_.tz_convert("America/New_York")
    nights = 0
    for d in pd.date_range(a.normalize(), b.normalize(), freq="D"):
        m = d + pd.Timedelta(hours=17)
        if d.day_of_week < 5 and a < m <= b:
            nights += 3 if d.day_of_week == 2 else 1
    return nights


# --------------------------------------------------------------------------- state
@dataclass
class _Position:
    direction: int
    kind: str                       # "S1", "failsafe", "S2"
    n: float
    unit_lots: float
    units: list = field(default_factory=list)      # (time, fill, lots)
    stop: float = 0.0
    last_fill: float = 0.0
    entry_day: pd.Timestamp | None = None
    spread_cost: float = 0.0
    slip_cost: float = 0.0


@dataclass
class _Shadow:
    direction: int = 0
    entry: float = 0.0
    stop: float = 0.0


def _floor_lots(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def sizing_equity(closed: float, start: float) -> float:
    """Closed equity; below the start, the notional account is cut 20% per full 10% drawdown."""
    if closed >= start:
        return closed
    steps = math.floor((start - closed) / (0.10 * start) + 1e-9)
    return start * (0.8 ** steps)


# --------------------------------------------------------------------------- engine
def run_turtle(h1: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, p: TurtleParams,
               daily: pd.DataFrame | None = None) -> dict:
    """Simulate one system on H1 candles. `h1` must include warm-up before `start` (60+ trading days).
    Returns trades, daily equity, skipped signals and the shadow-breakout log (System 1)."""
    from xau.research.signals import daily_bars

    b = h1.reset_index(drop=True)
    if daily is None:
        daily = daily_bars(b)
    lv = daily_levels(daily).set_index("day")
    day = pd.DatetimeIndex(trading_day(b["time_utc"]))
    raw = b["spread_points"].to_numpy(dtype=float) * p.point if "spread_points" in b else np.zeros(len(b))
    fallback = float(np.median(raw[raw > 0])) if (raw > 0).any() else 0.0
    spread = np.where(raw > 0, raw, fallback)
    o, h, lo, c = (b[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    t = b["time_utc"]
    tick, slip, oz = p.point, p.slippage_usd, p.contract_oz

    in_period = (day >= start.floor("D")) & (day <= end)
    idx = np.flatnonzero(in_period)
    closed = p.start_equity
    pos: _Position | None = None
    shadow = _Shadow()
    last_shadow_win = False
    trades, skipped, shadow_log, equity = [], [], [], {}

    def close_position(i: int, price: float, reason: str) -> None:
        nonlocal closed, pos
        assert pos is not None
        exit_time = t.iloc[i]
        gross = sum((price - f) * lots * oz * pos.direction for _, f, lots in pos.units)
        swap_pts = p.swap_long_points if pos.direction > 0 else p.swap_short_points
        swap = sum(nights_between(tt, exit_time) * swap_pts * p.point * oz * lots for tt, _, lots in pos.units)
        if pos.direction < 0:                          # a short buys back at the ask
            pos.spread_cost += spread[i] * sum(lots for *_, lots in pos.units) * oz
        net = gross + swap
        lots_total = sum(lots for *_, lots in pos.units)
        risk0 = p.stop_n * pos.n * pos.unit_lots * oz
        closed += net
        trades.append({
            "system": p.system, "kind": pos.kind, "direction": "long" if pos.direction > 0 else "short",
            "entry_time": pos.units[0][0], "entry_price": pos.units[0][1], "units": len(pos.units),
            "unit_lots": pos.unit_lots, "lots_total": lots_total, "n_at_entry": pos.n,
            "avg_entry": sum(f * lots for _, f, lots in pos.units) / lots_total,
            "exit_time": exit_time, "exit_price": price, "exit_reason": reason, "gross_usd": gross,
            "swap_usd": swap, "spread_usd": pos.spread_cost, "slippage_usd": pos.slip_cost, "net_usd": net,
            "risk_usd": risk0, "net_r": net / risk0 if risk0 > 0 else np.nan, "equity_after": closed,
            "hold_days": (exit_time - pos.units[0][0]).total_seconds() / 86400})
        pos = None

    def add_unit(i: int, fill: float, lots: float) -> None:
        assert pos is not None
        pos.units.append((t.iloc[i], fill, lots))
        pos.last_fill = fill
        pos.stop = fill - pos.direction * p.stop_n * pos.n
        pos.slip_cost += slip * lots * oz
        if pos.direction > 0:
            pos.spread_cost += spread[i] * lots * oz

    for i in idx:
        d = day[i]
        if d not in lv.index:
            continue
        L = lv.loc[d]
        n_prev = L["n_prev"]
        if not np.isfinite(n_prev):
            continue
        ask_o, ask_h = o[i] + spread[i], h[i] + spread[i]
        hi_e, lo_e = L[f"hi{p.entry_days}"], L[f"lo{p.entry_days}"]      # this system's entry channel
        exited = False

        # -- 1. shadow 20-day breakout (System 1 skip rule): exits first
        if p.system == "S1" and shadow.direction != 0:
            if shadow.direction > 0:
                lvl = max(shadow.stop, L["lo10"])
                if lo[i] <= lvl:
                    px = min(o[i], lvl)
                    last_shadow_win = px > shadow.entry
                    shadow_log.append({"time": t.iloc[i], "direction": "long", "entry": shadow.entry, "exit": px,
                                       "winner": last_shadow_win})
                    shadow = _Shadow()
            else:
                lvl = min(shadow.stop, L["hi10"])
                if h[i] >= lvl:
                    px = max(o[i], lvl)
                    last_shadow_win = px < shadow.entry
                    shadow_log.append({"time": t.iloc[i], "direction": "short", "entry": shadow.entry, "exit": px,
                                       "winner": last_shadow_win})
                    shadow = _Shadow()

        # -- 2. open position: stop / exit channel, then adds, then the stop again
        if pos is not None:
            if pos.direction > 0:
                exit_lvl = L["lo10"] if pos.kind in ("S1", "failsafe") else L["lo20"]
                lvl = max(pos.stop, exit_lvl)
                if lo[i] <= lvl:
                    close_position(i, min(o[i], lvl) - slip, "stop" if pos.stop >= exit_lvl else "exit_channel")
                    exited = True
            else:
                exit_lvl = L["hi10"] if pos.kind in ("S1", "failsafe") else L["hi20"]
                lvl = min(pos.stop, exit_lvl)
                if ask_h >= lvl:
                    close_position(i, max(ask_o, lvl) + slip, "stop" if pos.stop <= exit_lvl else "exit_channel")
                    exited = True
            if pos is not None:
                while len(pos.units) < p.max_units:
                    nxt = pos.last_fill + pos.direction * p.add_every_n * pos.n
                    if pos.direction > 0 and ask_h >= nxt:
                        add_unit(i, max(ask_o, nxt) + slip, pos.unit_lots)
                    elif pos.direction < 0 and lo[i] <= nxt:
                        add_unit(i, min(o[i], nxt) - slip, pos.unit_lots)
                    else:
                        break
                if pos.direction > 0 and lo[i] <= pos.stop:
                    close_position(i, pos.stop - slip, "stop")
                    exited = True
                elif pos.direction < 0 and ask_h >= pos.stop:
                    close_position(i, pos.stop + slip, "stop")
                    exited = True

        # -- 3. entries (flat, not in the hour of an exit)
        long_e, short_e = ask_h > hi_e, lo[i] < lo_e              # S1: 20-day channel, S2: 55-day channel
        if p.system == "S1":
            new_breakout = shadow.direction == 0 and (long_e or short_e)
            long55, short55 = ask_h > L["hi55"], lo[i] < L["lo55"]
        else:
            new_breakout, long55, short55 = False, False, False
        if pos is None and not exited:
            side, kind, level = 0, None, None
            if p.system == "S2":
                if long_e or short_e:
                    side, kind = _pick_side(long_e, short_e, ask_o, o[i], hi_e, lo_e), "S2"
                    level = hi_e if side > 0 else lo_e
            else:
                if new_breakout and not last_shadow_win:
                    side, kind = _pick_side(long_e, short_e, ask_o, o[i], hi_e, lo_e), "S1"
                    level = hi_e if side > 0 else lo_e
                elif long55 or short55:
                    side, kind = _pick_side(long55, short55, ask_o, o[i], L["hi55"], L["lo55"]), "failsafe"
                    level = L["hi55"] if side > 0 else L["lo55"]
                elif new_breakout and last_shadow_win:
                    skipped.append({"time": t.iloc[i], "reason": "previous 20-day breakout was a winner"})
            if side != 0:
                eq = sizing_equity(closed, p.start_equity)
                lots = _floor_lots(p.risk_fraction * eq / (n_prev * p.contract_oz), p.lot_step)
                if lots < p.min_lot:
                    skipped.append({"time": t.iloc[i], "reason": "Unit below the minimum lot"})
                else:
                    pos = _Position(direction=side, kind=kind, n=float(n_prev), unit_lots=lots, entry_day=d)
                    fill = (max(ask_o, level + tick) + slip) if side > 0 else (min(o[i], level - tick) - slip)
                    add_unit(i, fill, lots)
                    while len(pos.units) < p.max_units:        # a fast hour can add more Units at once
                        nxt = pos.last_fill + side * p.add_every_n * pos.n
                        if side > 0 and ask_h >= nxt:
                            add_unit(i, nxt + slip, lots)
                        elif side < 0 and lo[i] <= nxt:
                            add_unit(i, nxt - slip, lots)
                        else:
                            break
                    if (side > 0 and lo[i] <= pos.stop and o[i] > pos.stop) or \
                       (side < 0 and ask_h >= pos.stop and ask_o < pos.stop):
                        close_position(i, pos.stop - slip if side > 0 else pos.stop + slip, "stop")

        # -- 4. a new 20-day breakout starts a shadow trade (after the skip decision used the old result)
        if p.system == "S1" and new_breakout:
            sd = _pick_side(long_e, short_e, ask_o, o[i], hi_e, lo_e)
            ent = max(o[i], hi_e) if sd > 0 else min(o[i], lo_e)
            shadow = _Shadow(direction=sd, entry=ent, stop=ent - sd * p.stop_n * n_prev)

        # -- 5. end of the trading day: mark to market
        last_of_day = i + 1 >= len(b) or day[i + 1] != d
        if last_of_day:
            mtm = closed
            if pos is not None:
                px = c[i] if pos.direction > 0 else c[i] + spread[i]
                mtm += sum((px - f) * lots * oz * pos.direction for _, f, lots in pos.units)
            equity[d] = mtm

    if pos is not None:
        i_last = idx[-1]
        px = c[i_last] - slip if pos.direction > 0 else c[i_last] + spread[i_last] + slip
        close_position(i_last, px, "period_end")
        equity[day[i_last]] = closed
    return {"trades": pd.DataFrame(trades), "equity": pd.Series(equity, dtype=float).sort_index(),
            "skipped": pd.DataFrame(skipped), "shadow": pd.DataFrame(shadow_log), "params": p}


def _pick_side(up: bool, down: bool, ask_open: float, bid_open: float, hi: float, lo: float) -> int:
    """Both levels broken in one hour: take the side whose level is nearer the open."""
    if up and down:
        return 1 if abs(hi - ask_open) <= abs(bid_open - lo) else -1
    return 1 if up else -1


# --------------------------------------------------------------------------- report
def max_drawdown(eq: pd.Series, start: float) -> tuple[float, float]:
    """Largest fall from a running peak (USD and as a share of that peak)."""
    vals = np.concatenate([[start], eq.to_numpy(dtype=float)])
    peak = np.maximum.accumulate(vals)
    dd = peak - vals
    k = int(dd.argmax())
    return float(dd[k]), float(dd[k] / peak[k]) if peak[k] > 0 else 0.0


def longest_losing_streak(net: pd.Series) -> int:
    best = cur = 0
    for x in net:
        cur = cur + 1 if x <= 0 else 0
        best = max(best, cur)
    return best


def report(res: dict, buy_hold_usd: float | None = None) -> dict:
    t, eq, p = res["trades"], res["equity"], res["params"]
    out = {"system": p.system, "trades": len(t)}
    if t.empty:
        return out
    win = t["net_usd"] > 0
    avg_w = t.loc[win, "net_usd"].mean() if win.any() else 0.0
    avg_l = -t.loc[~win, "net_usd"].mean() if (~win).any() else np.nan
    dd_usd, dd_pct = max_drawdown(eq, p.start_equity)
    yearly = eq.groupby(eq.index.year).last()
    yearly = yearly.diff().fillna(yearly.iloc[0] - p.start_equity)
    top3 = t["net_usd"].nlargest(3).sum()
    total = float(t["net_usd"].sum())
    out.update({
        "win_rate": float(win.mean()), "avg_win_usd": float(avg_w), "avg_loss_usd": float(avg_l),
        "payoff": float(avg_w / avg_l) if avg_l and avg_l > 0 else np.nan,
        "expectancy_r": float(t["net_r"].mean()), "total_net_usd": total,
        "return_pct": total / p.start_equity, "max_dd_usd": dd_usd, "max_dd_pct": dd_pct,
        "longest_losing_streak": longest_losing_streak(t["net_usd"]),
        "long_net_usd": float(t.loc[t["direction"] == "long", "net_usd"].sum()),
        "short_net_usd": float(t.loc[t["direction"] == "short", "net_usd"].sum()),
        "longs": int((t["direction"] == "long").sum()), "shorts": int((t["direction"] == "short").sum()),
        "top3_share": float(top3 / total) if total > 0 else np.nan, "yearly": yearly,
        "swap_usd": float(t["swap_usd"].sum()), "spread_usd": float(t["spread_usd"].sum()),
        "slippage_usd": float(t["slippage_usd"].sum()), "avg_units": float(t["units"].mean()),
        "avg_hold_days": float(t["hold_days"].mean()), "skipped": len(res["skipped"]),
        "buy_hold_usd": buy_hold_usd,
    })
    out["passes"] = bool(total > 0 and 0.30 <= out["win_rate"] <= 0.45 and (out["payoff"] or 0) >= 2.0
                         and dd_pct <= 0.25)
    return out
