"""Market anatomy, part 1: the clock. A description of how gold moves through the trading day.
Nothing here is a strategy; patterns found here become hypotheses for the signal study.

Every measure is in units of the previous day's daily ATR, so 2021 ($1,800 gold) and 2024
($2,600 gold) compare. Times are shown in Nairobi time (EAT, UTC+3, no daylight saving); because
London and New York change their clocks, the same session sits one hour earlier in EAT during UK
summer time, so the activity profile is shown separately for UK winter and UK summer.

Sessions used to split the trading day (00:00-24:00 UTC, Sunday evening counts toward Monday):
* asia     : 00:00 UTC to 07:00 London
* london   : 07:00 London to 08:00 New York
* new_york : 08:00 New York to 17:00 New York
* late     : 17:00 New York to 24:00 UTC
Asian range (for transitions) = the configured asian_range window (00:00-06:00 UTC).
"""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from xau.engine.sessions import EAT, in_window, trading_day
from xau.settings import SessionWindow

SESSION_ORDER = ["asia", "london", "new_york", "late"]

# Fixed clock events for gold, each in its own market's clock. Bars are 15 minutes, so 08:20 New York
# (COMEX gold open) is measured on the 08:15 bar that contains it.
CLOCK_EVENTS = [
    ("Tokyo open", "Asia/Tokyo", time(9, 0)),
    ("Shanghai Gold Exchange open", "Asia/Shanghai", time(9, 0)),
    ("London open", "Europe/London", time(8, 0)),
    ("LBMA gold auction AM", "Europe/London", time(10, 30)),
    ("COMEX gold open (bar 08:15)", "America/New_York", time(8, 15)),
    ("US data 08:30", "America/New_York", time(8, 30)),
    ("NYSE open", "America/New_York", time(9, 30)),
    ("US data 10:00", "America/New_York", time(10, 0)),
    ("LBMA gold auction PM", "Europe/London", time(15, 0)),
    ("London close", "Europe/London", time(16, 0)),
]


def _minutes(local: pd.Series) -> pd.Series:
    return local.dt.hour * 60 + local.dt.minute


def session_of(times: pd.Series) -> np.ndarray:
    """asia / london / new_york / late for each candle (by its open time)."""
    t = times.reset_index(drop=True)
    lon, ny = _minutes(t.dt.tz_convert("Europe/London")), _minutes(t.dt.tz_convert("America/New_York"))
    utc = _minutes(t)
    out = np.where(utc < 12 * 60, "asia", "late").astype(object)
    out[((lon >= 7 * 60) & (ny < 8 * 60) & (utc < 18 * 60)).to_numpy()] = "london"
    out[((ny >= 8 * 60) & (ny < 17 * 60)).to_numpy()] = "new_york"
    out[(t.dt.day_of_week == 6).to_numpy()] = "asia"          # Sunday reopen starts Monday's day
    return out


def prepare(bars: pd.DataFrame, daily_atr_prev: pd.Series) -> pd.DataFrame:
    """Add trading day, previous-day daily ATR, EAT clock, UK season and session to intraday bars."""
    b = bars.reset_index(drop=True).copy()
    b["trading_day"] = trading_day(b["time_utc"]).to_numpy()
    b["datr"] = b["trading_day"].map(daily_atr_prev)
    eat = b["time_utc"].dt.tz_convert(EAT)
    b["eat_slot"] = eat.dt.floor("30min").dt.strftime("%H:%M")
    b["eat_hour"] = eat.dt.hour
    b["uk_season"] = np.where(b["time_utc"].dt.tz_convert("Europe/London").map(lambda x: x.dst()).astype(bool),
                              "UK summer", "UK winter")
    b["session"] = session_of(b["time_utc"])
    b["year"] = b["trading_day"].dt.year
    return b.dropna(subset=["datr"])


def slot_order() -> list[str]:
    """EAT 30-minute slots in trading-day order: the day starts 00:00 UTC = 03:00 EAT."""
    return [f"{(3 + i // 2) % 24:02d}:{30 * (i % 2):02d}" for i in range(48)]


def _ci(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna()
    if len(x) < 2:
        return (np.nan, np.nan, np.nan)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def slot_table(b: pd.DataFrame) -> pd.DataFrame:
    """Per actual 30-minute period: range and move, then averaged per EAT slot (and UK season).
    Grouped by the period's own start time, not (trading day, slot): Monday's day holds both the Sunday
    23:00 UTC reopen and Monday's 23:00 UTC candles, which share an EAT slot but are a day apart."""
    g = b.assign(period=b["time_utc"].dt.floor("30min")).groupby(["period", "eat_slot", "uk_season"], sort=False)
    per = g.agg(high=("high", "max"), low=("low", "min"), open=("open", "first"), close=("close", "last"),
                datr=("datr", "first"), year=("year", "first")).reset_index()
    per["range_atr"] = (per["high"] - per["low"]) / per["datr"]
    per["move_atr"] = (per["close"] - per["open"]) / per["datr"]
    rows = []
    for (slot, season), grp in list(per.groupby(["eat_slot", "uk_season"])) + [
            ((s, "all year"), grp) for s, grp in per.groupby("eat_slot")]:
        m, lo, hi = _ci(grp["move_atr"])
        by_year = grp.groupby("year")["move_atr"].mean()
        rows.append({"eat_slot": slot, "season": season, "days": len(grp), "range_atr": grp["range_atr"].mean(),
                     "move_atr": m, "ci_low": lo, "ci_high": hi, "pct_up": (grp["move_atr"] > 0).mean(),
                     "years_up": int((by_year > 0).sum()), "years": len(by_year)})
    out = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(slot_order())}
    return out.sort_values(["season", "eat_slot"], key=lambda c: c.map(order) if c.name == "eat_slot" else c)


def session_table(b: pd.DataFrame) -> pd.DataFrame:
    """Per session: share of the day's movement (sum of candle ranges) and its average net move."""
    g = b.groupby(["trading_day", "session"])
    per = g.agg(open=("open", "first"), close=("close", "last"), datr=("datr", "first"),
                path=("high", "size")).reset_index()
    rng = b.assign(r=(b["high"] - b["low"]) / b["datr"]).groupby(["trading_day", "session"])["r"].sum()
    per = per.merge(rng.rename("travel_atr").reset_index(), on=["trading_day", "session"])
    per["move_atr"] = (per["close"] - per["open"]) / per["datr"]
    day_travel = per.groupby("trading_day")["travel_atr"].transform("sum")
    per["share"] = per["travel_atr"] / day_travel
    rows = []
    for s in SESSION_ORDER:
        grp = per[per["session"] == s]
        if grp.empty:
            continue
        m, lo, hi = _ci(grp["move_atr"])
        rows.append({"session": s, "days": len(grp), "share_of_travel": grp["share"].mean(), "move_atr": m,
                     "ci_low": lo, "ci_high": hi, "pct_up": (grp["move_atr"] > 0).mean()})
    return pd.DataFrame(rows)


def day_extremes(b: pd.DataFrame) -> pd.DataFrame:
    """For each trading day: the session and EAT hour of the day's high and of its low."""
    rows = []
    for day, g in b.groupby("trading_day", sort=True):
        if len(g) < 40:                       # skip stub days (holidays, half sessions)
            continue
        hi, lo = g["high"].idxmax(), g["low"].idxmin()
        rows.append({"trading_day": day, "high_session": g.at[hi, "session"], "high_eat_hour": g.at[hi, "eat_hour"],
                     "low_session": g.at[lo, "session"], "low_eat_hour": g.at[lo, "eat_hour"],
                     "up_day": g["close"].iloc[-1] > g["open"].iloc[0]})
    return pd.DataFrame(rows)


def transitions(b: pd.DataFrame, asian: SessionWindow) -> pd.DataFrame:
    """Per trading day: Asian range, what London did with it, and how New York followed London."""
    asia_mask = in_window(b["time_utc"], asian) & (b["time_utc"].dt.day_of_week != 6)
    rows = []
    for day, g in b.groupby("trading_day", sort=True):
        a = g[asia_mask.loc[g.index]]
        lon, ny = g[g["session"] == "london"], g[g["session"] == "new_york"]
        if len(a) < 16 or len(lon) < 8 or len(ny) < 16:
            continue
        ah, al, datr = a["high"].max(), a["low"].min(), g["datr"].iloc[0]
        up_hit, dn_hit = lon["high"] > ah, lon["low"] < al
        first = "none"
        if up_hit.any() or dn_hit.any():
            iu = up_hit.idxmax() if up_hit.any() else None
            idn = dn_hit.idxmax() if dn_hit.any() else None
            if iu is not None and (idn is None or iu < idn):
                first = "high"
            elif idn is not None and (iu is None or idn < iu):
                first = "low"
            else:
                first = "both_same_candle"

        def where(px: float, ah: float = ah, al: float = al) -> str:
            return "above" if px > ah else ("below" if px < al else "inside")

        rows.append({
            "trading_day": day, "asian_range_atr": (ah - al) / datr,
            "london_took": ("both" if up_hit.any() and dn_hit.any() else "high" if up_hit.any()
                            else "low" if dn_hit.any() else "neither"),
            "london_first": first,
            "london_close_vs_asia": where(lon["close"].iloc[-1]),
            "ny_close_vs_asia": where(ny["close"].iloc[-1]),
            "london_move_atr": (lon["close"].iloc[-1] - lon["open"].iloc[0]) / datr,
            "ny_move_atr": (ny["close"].iloc[-1] - ny["open"].iloc[0]) / datr,
        })
    return pd.DataFrame(rows)


def transition_summary(tr: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"london_took": tr["london_took"].value_counts(normalize=True).rename("share").to_frame()}
    rows = []
    for side, cont in (("high", "above"), ("low", "below")):
        g = tr[tr["london_first"] == side]
        if g.empty:
            continue
        rows.append({"london_broke_first": f"Asian {side}", "days": len(g),
                     "london_ends_beyond": (g["london_close_vs_asia"] == cont).mean(),
                     "london_ends_inside": (g["london_close_vs_asia"] == "inside").mean(),
                     "london_ends_opposite_side": ((g["london_close_vs_asia"] != cont)
                                                   & (g["london_close_vs_asia"] != "inside")).mean(),
                     "ny_ends_beyond": (g["ny_close_vs_asia"] == cont).mean(),
                     "ny_ends_opposite_side": ((g["ny_close_vs_asia"] != cont)
                                               & (g["ny_close_vs_asia"] != "inside")).mean()})
    out["after_first_break"] = pd.DataFrame(rows)
    sign = np.sign(tr["london_move_atr"])
    ny_in_lon_dir = tr["ny_move_atr"] * sign
    rows = []
    for label, mask in (("all days", sign != 0),
                        ("London moved > 0.5 daily ATR", tr["london_move_atr"].abs() > 0.5),
                        ("London moved < 0.25 daily ATR", (tr["london_move_atr"].abs() < 0.25) & (sign != 0))):
        g = ny_in_lon_dir[mask]
        m, lo, hi = _ci(g)
        rows.append({"days": label, "n": int(mask.sum()), "ny_same_direction": (g > 0).mean(),
                     "ny_move_in_london_dir_atr": m, "ci_low": lo, "ci_high": hi})
    out["london_to_ny"] = pd.DataFrame(rows)
    return out


def clock_events(b: pd.DataFrame, horizon_bars: int = 4, before_bars: int = 4) -> pd.DataFrame:
    """For each fixed clock event: the event candle's range vs the hour before it, and the move over
    the next hour (from the event candle's open), all in daily ATR. Includes every weekday, news or not."""
    b = b.reset_index(drop=True)
    rng = ((b["high"] - b["low"]) / b["datr"]).to_numpy()
    o, c, datr = b["open"].to_numpy(), b["close"].to_numpy(), b["datr"].to_numpy()
    t = b["time_utc"]
    rows = []
    for name, tz, clock in CLOCK_EVENTS:
        local = t.dt.tz_convert(tz)
        idx = np.flatnonzero(((local.dt.hour == clock.hour) & (local.dt.minute == clock.minute)).to_numpy())
        idx = idx[(idx >= before_bars) & (idx + horizon_bars <= len(b))]
        if len(idx) == 0:
            continue
        before = np.array([rng[i - before_bars:i].mean() for i in idx])
        move = (c[idx + horizon_bars - 1] - o[idx]) / datr[idx]
        m, lo, hi = _ci(pd.Series(move))
        eat = t.iloc[idx].dt.tz_convert(EAT).dt.strftime("%H:%M").value_counts()
        rows.append({"event": name, "eat_times": " / ".join(sorted(eat.index[:2])), "days": len(idx),
                     "event_range_atr": rng[idx].mean(), "hour_before_range_atr": before.mean(),
                     "spike_x": rng[idx].mean() / before.mean() if before.mean() > 0 else np.nan,
                     "next_hour_move_atr": m, "ci_low": lo, "ci_high": hi, "pct_up": (move > 0).mean()})
    return pd.DataFrame(rows)
