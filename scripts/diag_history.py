"""One-off diagnostic (read-only): how deep MT5 history goes, and where the long gaps are.

Run from the repo root with the venv active:  python scripts/diag_history.py
It changes nothing in MT5 or the database.
"""
from __future__ import annotations

from datetime import UTC, datetime

import MetaTrader5 as mt5
import pandas as pd

from xau.data.ingest import load_bars
from xau.data.quality import classify_gaps
from xau.db.session import get_engine
from xau.settings import get_config, get_env

cfg = get_config()
env = get_env()
symbol = cfg.instrument.symbol

# 1) Terminal setting that caps how much history Python can read
kwargs = {"path": env.mt5_terminal_path} if env.mt5_terminal_path else {}
if mt5.initialize(**kwargs):
    info = mt5.terminal_info()
    print(f"Terminal path : {info.path}")
    print(f"Max bars      : {info.maxbars:,}  (Unlimited shows as a very large number)")
    for tf_name in ("M15", "M5"):
        rates = mt5.copy_rates_range(symbol, getattr(mt5, f"TIMEFRAME_{tf_name}"),
                                     datetime(2015, 1, 1, tzinfo=UTC), datetime.now(UTC))
        if rates is not None and len(rates):
            first = pd.to_datetime(rates["time"][0], unit="s")
            print(f"{tf_name:>4} in terminal: {len(rates):,} bars, earliest {first:%Y-%m-%d}")
    mt5.shutdown()
else:
    print("Could not connect to MT5:", mt5.last_error())

# 2) Where the long gaps sit, per year, on the stored H1 data
engine = get_engine()
print()
for tf in ("H1",):
    df = load_bars(engine, symbol, tf)
    gaps = classify_gaps(df, tf, cfg.quality.daily_break_max_minutes, cfg.quality.critical_gap_hours)
    long_gaps = gaps[gaps["kind"] == "long_gap"].copy()
    df["year"] = df["time_utc"].dt.year
    long_gaps["year"] = long_gaps["missing_from"].dt.year
    long_gaps["start_hour"] = long_gaps["missing_from"].dt.hour
    bars = df.groupby("year").size().rename("bars")
    per_year = long_gaps.groupby("year").agg(
        long_gaps=("hours", "size"), median_hours=("hours", "median"),
        first=("missing_from", "min"), last=("missing_from", "max"),
    )
    summary = pd.concat([bars, per_year], axis=1).fillna({"long_gaps": 0})
    print(f"{tf} bars and long gaps per year:")
    print(summary.to_string())
    if not long_gaps.empty:
        print(f"\nMost common UTC start hour of long gaps: {long_gaps['start_hour'].mode().iloc[0]}:00")
        print("\nFive examples:")
        print(long_gaps.head(5)[["missing_from", "next_bar", "hours"]].to_string(index=False))
