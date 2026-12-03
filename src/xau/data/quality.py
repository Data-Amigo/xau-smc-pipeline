"""Data quality checks for price bars (Technical Design, section 7).

Each check returns a CheckResult. A failed *critical* check blocks backtesting until explained.
All thresholds come from the `quality` section of strategy_config.yaml.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from xau.settings import TIMEFRAME_MINUTES, QualityConfig

CRITICAL, WARNING = "critical", "warning"
MAX_EXAMPLES = 10


@dataclass
class CheckResult:
    name: str
    severity: str
    passed: bool
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityReport:
    symbol: str
    timeframe: str
    rows: int
    first_bar: str | None
    last_bar: str | None
    point: float | None
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == CRITICAL)

    @property
    def warnings(self) -> int:
        return sum(1 for c in self.checks if c.severity == WARNING and not c.passed)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (numpy and pandas values converted) for the ingestion_log.quality column."""
        d = asdict(self)
        d["passed"] = self.passed
        return json.loads(json.dumps(d, default=_json_default))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp, pd.Timedelta)):
        return o.isoformat()
    return str(o)


def _ts(values) -> list[str]:
    return [pd.Timestamp(v).isoformat() for v in list(values)[:MAX_EXAMPLES]]


def infer_point(df: pd.DataFrame) -> float:
    """Smallest price step in the data (e.g. 0.001 for a 3-digit gold quote)."""
    prices = pd.concat([df["open"], df["high"], df["low"], df["close"]]).dropna().astype(float)
    for decimals in range(0, 6):
        scaled = prices * 10**decimals
        if np.allclose(scaled, np.round(scaled), rtol=0, atol=1e-6):
            return 10.0**-decimals
    return 1e-5


# ---------------------------------------------------------------------------- checks
def check_duplicates(df: pd.DataFrame) -> CheckResult:
    dup = df[df["time_utc"].duplicated(keep=False)]
    n = int(df["time_utc"].duplicated().sum())
    return CheckResult("duplicates", CRITICAL, n == 0,
                       "No duplicate timestamps" if n == 0 else f"{n} duplicate timestamps",
                       {"count": n, "examples": _ts(dup["time_utc"].unique())})


def check_ohlc(df: pd.DataFrame) -> CheckResult:
    body_hi = df[["open", "close"]].max(axis=1)
    body_lo = df[["open", "close"]].min(axis=1)
    bad = (df["low"] > body_lo) | (df["high"] < body_hi) | (df["low"] > df["high"]) | \
          (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    n = int(bad.sum())
    return CheckResult("ohlc_integrity", CRITICAL, n == 0,
                       "All candles have low <= open/close <= high and positive prices" if n == 0
                       else f"{n} candles break OHLC rules",
                       {"count": n, "examples": _ts(df.loc[bad, "time_utc"])})


MARKET_HOLIDAYS = {(12, 25), (1, 1)}   # gold is closed on Christmas Day and New Year's Day


def classify_gaps(df: pd.DataFrame, timeframe: str, daily_break_max_minutes: int,
                  critical_gap_hours: float = 6.0) -> pd.DataFrame:
    """One row per gap: where it starts, how long it is, and what kind of gap it is."""
    tf = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    t = df["time_utc"].sort_values().reset_index(drop=True)
    diff = t.diff()
    idx = diff[diff > tf].index
    rows = []
    for i in idx:
        prev_bar, next_bar = t[i - 1], t[i]
        missing_from = prev_bar + tf
        length = next_bar - missing_from
        days = pd.date_range(missing_from.normalize(), next_bar.normalize(), freq="D")
        has_saturday = any(d.weekday() == 5 for d in days)
        has_holiday = any((d.month, d.day) in MARKET_HOLIDAYS for d in days)
        hours = length.total_seconds() / 3600
        if has_saturday and hours <= 60:
            kind = "weekend"
        elif has_saturday and hours <= 108:
            kind = "long_weekend"          # e.g. Good Friday, or a holiday next to a weekend
        elif length <= pd.Timedelta(minutes=daily_break_max_minutes):
            kind = "daily_break"
        elif has_holiday and hours <= 48:
            kind = "holiday"
        elif hours <= critical_gap_hours:
            kind = "intraday_gap"
        else:
            kind = "long_gap"
        rows.append({"missing_from": missing_from, "next_bar": next_bar, "hours": round(hours, 2), "kind": kind})
    return pd.DataFrame(rows, columns=["missing_from", "next_bar", "hours", "kind"])


def check_gaps(df: pd.DataFrame, timeframe: str, cfg: QualityConfig) -> CheckResult:
    gaps = classify_gaps(df, timeframe, cfg.daily_break_max_minutes, cfg.critical_gap_hours)
    counts = gaps["kind"].value_counts().to_dict() if not gaps.empty else {}
    long_gaps = gaps[gaps["kind"] == "long_gap"]
    unexpected = gaps[gaps["kind"].isin(["intraday_gap", "long_gap"])]
    severity = CRITICAL if not long_gaps.empty else WARNING
    passed = unexpected.empty if long_gaps.empty else False
    summary = (f"{len(unexpected)} unexpected gaps ({len(long_gaps)} over {cfg.critical_gap_hours:g}h); "
               f"weekends {counts.get('weekend', 0)}, daily breaks {counts.get('daily_break', 0)}, "
               f"long weekends/holidays {counts.get('long_weekend', 0) + counts.get('holiday', 0)}")
    examples = [
        {"from": r.missing_from.isoformat(), "to": r.next_bar.isoformat(), "hours": r.hours, "kind": r.kind}
        for r in unexpected.sort_values("hours", ascending=False).head(MAX_EXAMPLES).itertuples()
    ]
    return CheckResult("gaps", severity, passed, summary, {"counts": counts, "largest_unexpected": examples})


def check_timezone(df: pd.DataFrame, timeframe: str, cfg: QualityConfig) -> CheckResult:
    """Gold reopens on Sunday around 22:00-23:00 UTC. If the data says otherwise, the server
    offset in .env is wrong."""
    if TIMEFRAME_MINUTES[timeframe] > 60:
        return CheckResult("timezone", CRITICAL, True, f"Skipped on {timeframe} (bar too long to locate the open)")
    gaps = classify_gaps(df, timeframe, cfg.daily_break_max_minutes, cfg.critical_gap_hours)
    opens = gaps[gaps["kind"].isin(["weekend", "long_weekend"])]["next_bar"]
    if opens.empty:
        return CheckResult("timezone", CRITICAL, True, "Not enough data to see a weekly open yet")
    weekday_mode = int(opens.dt.day_of_week.mode().iloc[0])
    hour_mode = int(opens.dt.hour.mode().iloc[0])
    ok = weekday_mode == 6 and hour_mode in cfg.expected_weekly_open_hours_utc
    breaks = gaps[gaps["kind"] == "daily_break"]["missing_from"]
    details = {
        "weekly_opens_seen": int(len(opens)),
        "most_common_weekly_open": f"{['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][weekday_mode]} {hour_mode:02d}:00 UTC",
        "most_common_daily_break_start_utc": f"{int(breaks.dt.hour.mode().iloc[0]):02d}:00" if not breaks.empty else None,
    }
    if ok:
        summary = f"Weekly open at {details['most_common_weekly_open']}: server offset looks right"
    else:
        # hours since Sunday 00:00 of that week (Sat = -24..-1, Sun = 0..23, Mon = 24..47)
        since_sunday = ((opens.dt.day_of_week + 1) % 7) * 24 + opens.dt.hour
        since_sunday = since_sunday.where(opens.dt.day_of_week != 5, opens.dt.hour - 24)
        observed = int(since_sunday.mode().iloc[0])
        nearest = min(cfg.expected_weekly_open_hours_utc, key=lambda h: abs(h - observed))
        details["suggested_offset_change_hours"] = observed - nearest
        details["how_to_fix"] = (f"Change SERVER_UTC_OFFSET_HOURS in .env by {observed - nearest:+d} "
                                 f"(new value = current {observed - nearest:+d}), then re-pull the data")
        summary = (f"Weekly open at {details['most_common_weekly_open']}, expected Sun "
                   f"{cfg.expected_weekly_open_hours_utc} UTC: check SERVER_UTC_OFFSET_HOURS")
    return CheckResult("timezone", CRITICAL, ok, summary, details)


def check_spikes(df: pd.DataFrame, cfg: QualityConfig) -> CheckResult:
    rng = df["high"] - df["low"]
    med = rng.rolling(200, min_periods=20).median().fillna(rng.median())
    big_range = rng > cfg.spike_range_multiple * med
    gap_open = (df["open"] - df["close"].shift()).abs()
    big_gap = gap_open > cfg.spike_gap_multiple * med
    flagged = df[big_range | big_gap]
    n = len(flagged)
    return CheckResult("spikes", WARNING, n == 0,
                       "No abnormal candles" if n == 0 else f"{n} candles flagged for review",
                       {"range_spikes": int(big_range.sum()), "gap_opens": int(big_gap.sum()),
                        "examples": _ts(flagged["time_utc"])})


def check_spread(df: pd.DataFrame, point: float, cfg: QualityConfig) -> CheckResult:
    sp = df["spread_points"]
    med = float(sp[sp > 0].median()) if (sp > 0).any() else 0.0
    zero_or_neg = int((sp <= 0).sum())
    huge = int((sp > cfg.spread_multiple * med).sum()) if med > 0 else 0
    ok = zero_or_neg == 0 and huge == 0
    return CheckResult("spread_sanity", WARNING, ok,
                       f"Median spread {med:.0f} points (${med * point:.2f}); "
                       f"{zero_or_neg} zero/negative, {huge} over {cfg.spread_multiple:g}x median",
                       {"median_points": med, "median_usd": round(med * point, 4),
                        "zero_or_negative": zero_or_neg, "abnormally_wide": huge})


def check_cross_timeframe(m5: pd.DataFrame, h1: pd.DataFrame, point: float, cfg: QualityConfig) -> CheckResult:
    """Rebuild H1 from M5 and compare with the stored H1."""
    if m5.empty or h1.empty:
        return CheckResult("cross_timeframe", CRITICAL, True, "Skipped: needs both M5 and H1 data")
    agg = (m5.set_index("time_utc").resample("1h")
           .agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna())
    ref = h1.set_index("time_utc")[["open", "high", "low", "close"]]
    common = agg.index.intersection(ref.index)
    if len(common) == 0:
        return CheckResult("cross_timeframe", CRITICAL, True, "Skipped: M5 and H1 do not overlap yet")
    diff = (agg.loc[common] - ref.loc[common]).abs()
    tol = cfg.cross_tf_tolerance_points * point + 1e-9
    bad = (diff > tol).any(axis=1)
    pct = 100 * bad.sum() / len(common)
    ok = pct <= cfg.cross_tf_max_mismatch_pct
    return CheckResult("cross_timeframe", CRITICAL, ok,
                       f"{int(bad.sum())} of {len(common)} hours differ ({pct:.2f}%; limit "
                       f"{cfg.cross_tf_max_mismatch_pct}%)",
                       {"hours_compared": int(len(common)), "mismatches": int(bad.sum()),
                        "mismatch_pct": round(float(pct), 3), "examples": _ts(common[bad.values])})


def check_completeness(df: pd.DataFrame, cfg: QualityConfig) -> CheckResult:
    days = df["time_utc"].dt.floor("D")
    counts = days.value_counts().sort_index()
    if len(counts) <= 2:
        return CheckResult("completeness", WARNING, True, "Too little data to judge")
    inner = counts.iloc[1:-1]                      # first and last day may be partial
    inner = inner[inner.index.day_of_week < 5]          # trading weekdays only
    typical = float(inner.median()) if not inner.empty else 0.0
    thin = inner[inner < cfg.completeness_min_ratio * typical]
    thin_days = [{"day": d.date().isoformat(), "bars": int(c)} for d, c in thin.head(MAX_EXAMPLES).items()]
    return CheckResult("completeness", WARNING, thin.empty,
                       f"Typical day has {typical:.0f} bars; {len(thin)} thin days",
                       {"typical_bars_per_day": typical, "thin_days": thin_days})


# ---------------------------------------------------------------------------- runner
def run_checks(df: pd.DataFrame, symbol: str, timeframe: str, cfg: QualityConfig,
               point: float | None = None, m5: pd.DataFrame | None = None,
               h1: pd.DataFrame | None = None) -> QualityReport:
    df = df.sort_values("time_utc").reset_index(drop=True)
    report = QualityReport(symbol, timeframe, len(df),
                           df["time_utc"].iloc[0].isoformat() if len(df) else None,
                           df["time_utc"].iloc[-1].isoformat() if len(df) else None, None)
    if df.empty:
        report.checks.append(CheckResult("has_data", CRITICAL, False, "No bars stored for this timeframe"))
        return report
    point = point or infer_point(df)
    report.point = point
    report.checks += [
        check_duplicates(df),
        check_ohlc(df),
        check_gaps(df, timeframe, cfg),
        check_timezone(df, timeframe, cfg),
        check_spikes(df, cfg),
        check_spread(df, point, cfg),
        check_completeness(df, cfg),
    ]
    if timeframe == "H1" and m5 is not None:
        report.checks.append(check_cross_timeframe(m5, df, point, cfg))
    return report
