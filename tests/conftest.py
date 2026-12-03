"""Shared test fixtures: an in-memory database and a fake MT5 with realistic gold trading hours."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from xau.data.mt5_client import BAR_COLUMNS, SymbolMeta
from xau.db.models import Base
from xau.settings import TIMEFRAME_MINUTES, load_strategy_config

REPO = Path(__file__).resolve().parents[1]


def trading_minutes(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Gold CFD hours in UTC (US winter): Sun 23:00 -> Fri 22:00, daily break 22:00-23:00."""
    wd, hr = index.day_of_week, index.hour
    open_ = (wd < 4) & (hr != 22)                      # Mon-Thu, except the daily break hour
    open_ |= (wd == 4) & (hr < 22)                     # Friday until 22:00
    open_ |= (wd == 6) & (hr == 23)                    # Sunday reopen at 23:00
    return index[open_]


def make_m5(start: str, end: str, seed: int = 7, price: float = 3600.0) -> pd.DataFrame:
    idx = trading_minutes(pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left"))
    rng = np.random.default_rng(seed)
    closes = price + np.cumsum(rng.normal(0, 0.8, len(idx)))
    opens = np.concatenate([[price], closes[:-1]])
    wick = np.abs(rng.normal(0, 0.4, (2, len(idx))))
    df = pd.DataFrame({
        "time_utc": idx,
        "open": np.round(opens, 3),
        "high": np.round(np.maximum(opens, closes) + wick[0], 3),
        "low": np.round(np.minimum(opens, closes) - wick[1], 3),
        "close": np.round(closes, 3),
        "tick_volume": rng.integers(50, 500, len(idx)),
        "spread_points": rng.integers(150, 250, len(idx)),
    })
    return df


def aggregate(m5: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    rule = f"{TIMEFRAME_MINUTES[timeframe]}min"
    out = (m5.set_index("time_utc").resample(rule)
           .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum",
                 "spread_points": "min"}).dropna().reset_index())
    out["tick_volume"] = out["tick_volume"].astype("int64")
    out["spread_points"] = out["spread_points"].astype("int64")
    return out[BAR_COLUMNS]


class FakeMT5:
    """Same interface as MT5Client, serving pre-built frames. Can be told to fail on a month."""

    def __init__(self, frames: dict[str, pd.DataFrame], fail_month: str | None = None) -> None:
        self.frames = frames
        self.fail_month = fail_month
        self.calls: list[tuple[str, datetime, datetime]] = []

    def connect(self) -> None: ...
    def shutdown(self) -> None: ...

    def symbol_meta(self, symbol: str) -> SymbolMeta:
        return SymbolMeta(symbol, 3, 0.001, 100.0)

    def rates_range(self, symbol, timeframe, start_utc, end_utc) -> pd.DataFrame:
        self.calls.append((timeframe, start_utc, end_utc))
        if self.fail_month and f"{start_utc:%Y-%m}" == self.fail_month:
            raise RuntimeError("simulated MT5 failure")
        df = self.frames[timeframe]
        mask = (df["time_utc"] >= pd.Timestamp(start_utc)) & (df["time_utc"] < pd.Timestamp(end_utc))
        return df.loc[mask, BAR_COLUMNS].reset_index(drop=True)


@pytest.fixture
def cfg():
    return load_strategy_config(REPO / "config" / "strategy_config.yaml")


@pytest.fixture
def engine():
    url = os.environ.get("TEST_DATABASE_URL", "sqlite+pysqlite:///:memory:")
    eng = create_engine(url, future=True)
    Base.metadata.drop_all(eng)
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)


@pytest.fixture(scope="session")
def m5_frame():
    return make_m5("2024-01-01", "2024-03-01")


@pytest.fixture
def fake_mt5(m5_frame):
    return FakeMT5({"M5": m5_frame, "M15": aggregate(m5_frame, "M15"),
                    "H1": aggregate(m5_frame, "H1"), "H4": aggregate(m5_frame, "H4")})
