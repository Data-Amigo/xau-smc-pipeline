"""Thin wrapper around the MetaTrader5 package (Windows only).

Everything MT5-specific lives here, so the rest of the code can be tested on any machine
with a fake client that has the same three methods: connect, symbol_meta, rates_range.

Time handling: MT5 returns bar times as epoch seconds expressed in the *broker server's* clock.
We convert to true UTC with SERVER_UTC_OFFSET_HOURS (server time = UTC + offset), and convert
requested UTC ranges back to server time before asking MT5.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import pandas as pd

BAR_COLUMNS = ["time_utc", "open", "high", "low", "close", "tick_volume", "spread_points"]


@dataclass(frozen=True)
class SymbolMeta:
    symbol: str
    digits: int
    point: float
    contract_size: float


class PriceSource(Protocol):
    def connect(self) -> None: ...
    def symbol_meta(self, symbol: str) -> SymbolMeta: ...
    def rates_range(self, symbol: str, timeframe: str, start_utc: datetime, end_utc: datetime) -> pd.DataFrame: ...
    def shutdown(self) -> None: ...


class MT5Error(RuntimeError):
    pass


class MT5Client:
    def __init__(self, server_utc_offset_hours: float = 0.0, terminal_path: str | None = None,
                 login: int | None = None, password: str | None = None, server: str | None = None) -> None:
        self.offset = timedelta(hours=server_utc_offset_hours)
        self.terminal_path = terminal_path
        self.login, self.password, self.server = login, password, server
        self._mt5 = None

    # -- connection -------------------------------------------------------------
    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # noqa: N813  (Windows-only package)
        except ImportError as exc:  # pragma: no cover - only on non-Windows machines
            raise MT5Error("The MetaTrader5 package is not installed. It runs on Windows only.") from exc
        kwargs: dict = {}
        if self.terminal_path:
            kwargs["path"] = self.terminal_path
        if self.login:
            kwargs.update(login=self.login, password=self.password, server=self.server)
        if not mt5.initialize(**kwargs):
            raise MT5Error(f"MT5 initialize failed: {mt5.last_error()}. Is the terminal open and logged in?")
        self._mt5 = mt5

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def _api(self):
        if self._mt5 is None:
            raise MT5Error("Not connected. Call connect() first.")
        return self._mt5

    # -- data -------------------------------------------------------------------
    def symbol_meta(self, symbol: str) -> SymbolMeta:
        mt5 = self._api()
        if not mt5.symbol_select(symbol, True):
            raise MT5Error(f"Symbol {symbol} not available in Market Watch: {mt5.last_error()}")
        info = mt5.symbol_info(symbol)
        if info is None:
            raise MT5Error(f"No symbol info for {symbol}: {mt5.last_error()}")
        return SymbolMeta(symbol=symbol, digits=info.digits, point=info.point,
                          contract_size=info.trade_contract_size)

    def rates_range(self, symbol: str, timeframe: str, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        mt5 = self._api()
        tf_const = getattr(mt5, f"TIMEFRAME_{timeframe}", None)
        if tf_const is None:
            raise MT5Error(f"Unknown timeframe {timeframe}")
        # MT5 interprets request datetimes on the server clock; send server-clock values tagged UTC.
        start_srv = (start_utc + self.offset).replace(tzinfo=UTC)
        end_srv = (end_utc + self.offset).replace(tzinfo=UTC)
        rates = mt5.copy_rates_range(symbol, tf_const, start_srv, end_srv)
        if rates is None:
            raise MT5Error(f"copy_rates_range failed for {symbol} {timeframe}: {mt5.last_error()}")
        return rates_to_frame(rates, self.offset)


def rates_to_frame(rates, offset: timedelta) -> pd.DataFrame:
    """Convert MT5's structured array to our bar frame with true-UTC timestamps."""
    df = pd.DataFrame(rates)
    if df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    df["time_utc"] = pd.to_datetime(df["time"], unit="s", utc=True) - offset
    df = df.rename(columns={"spread": "spread_points"})
    return df[BAR_COLUMNS].sort_values("time_utc").reset_index(drop=True)


def utcnow() -> datetime:
    return datetime.now(UTC)
