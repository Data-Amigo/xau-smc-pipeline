"""Database tables (Technical Design, section 5).

Times are stored in UTC. Prices are NUMERIC, not float, so values never drift.
JSON columns use JSONB on PostgreSQL and plain JSON elsewhere (tests use SQLite).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")
Price = Numeric(14, 5)
# SQLite (tests) only auto-increments plain INTEGER primary keys; PostgreSQL gets BIGINT.
BigId = BigInteger().with_variant(Integer(), "sqlite")


class Base(DeclarativeBase):
    pass


class Bar(Base):
    __tablename__ = "bars"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(4), primary_key=True)
    time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[Decimal] = mapped_column(Price, nullable=False)
    high: Mapped[Decimal] = mapped_column(Price, nullable=False)
    low: Mapped[Decimal] = mapped_column(Price, nullable=False)
    close: Mapped[Decimal] = mapped_column(Price, nullable=False)
    tick_volume: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    spread_points: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class IngestionLog(Base):
    __tablename__ = "ingestion_log"

    id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(4), nullable=False)
    from_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    to_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rows_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_added: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")  # running|ok|warning|failed|check
    message: Mapped[str | None] = mapped_column(Text)
    quality: Mapped[dict[str, Any] | None] = mapped_column(JSONType)


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    run_id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    variant: Mapped[str] = mapped_column(String(8), nullable=False)
    is_baseline: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    git_commit: Mapped[str | None] = mapped_column(String(40))
    period_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    period_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Signal(Base):
    __tablename__ = "signals"

    signal_id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("backtest_runs.run_id", ondelete="CASCADE"))
    source: Mapped[str] = mapped_column(String(8), nullable=False)  # backtest | live
    variant: Mapped[str] = mapped_column(String(8), nullable=False)
    time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    direction: Mapped[str] = mapped_column(String(5), nullable=False)  # long | short
    swept_level: Mapped[Decimal | None] = mapped_column(Price)
    sweep_extreme: Mapped[Decimal | None] = mapped_column(Price)
    mss_level: Mapped[Decimal | None] = mapped_column(Price)
    fvg_low: Mapped[Decimal | None] = mapped_column(Price)
    fvg_high: Mapped[Decimal | None] = mapped_column(Price)
    entry: Mapped[Decimal] = mapped_column(Price, nullable=False)
    stop: Mapped[Decimal] = mapped_column(Price, nullable=False)
    target: Mapped[Decimal] = mapped_column(Price, nullable=False)
    features: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    chart_path: Mapped[str | None] = mapped_column(Text)


class Trade(Base):
    __tablename__ = "trades"

    trade_id: Mapped[int] = mapped_column(BigId, primary_key=True, autoincrement=True)
    signal_id: Mapped[int] = mapped_column(ForeignKey("signals.signal_id", ondelete="CASCADE"), nullable=False)
    entry_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    entry_price: Mapped[Decimal | None] = mapped_column(Price)
    exit_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    exit_price: Mapped[Decimal | None] = mapped_column(Price)
    exit_reason: Mapped[str | None] = mapped_column(String(16))  # stop|target|time|cancelled|skipped
    lots: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    risk_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    pnl_usd: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    outcome_r: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
    mae_r: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
    mfe_r: Mapped[Decimal | None] = mapped_column(Numeric(8, 3))
    sizing_note: Mapped[str | None] = mapped_column(Text)


class Equity(Base):
    __tablename__ = "equity"

    run_id: Mapped[int] = mapped_column(
        ForeignKey("backtest_runs.run_id", ondelete="CASCADE"), primary_key=True
    )
    time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    balance: Mapped[Decimal] = mapped_column(Numeric(14, 2), nullable=False)
    drawdown_pct: Mapped[Decimal] = mapped_column(Numeric(7, 3), nullable=False)


Index("ix_ingestion_log_symbol_tf", IngestionLog.symbol, IngestionLog.timeframe, IngestionLog.started_at)
Index("ix_signals_run", Signal.run_id)
Index("ix_signals_variant_time", Signal.variant, Signal.time_utc)
Index("ix_trades_signal", Trade.signal_id)
