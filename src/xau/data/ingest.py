"""Pull bars from a price source into the `bars` table (Technical Design, section 6).

* Chunked: one calendar month per request, so a failure loses one month, not everything.
* Idempotent: inserts skip rows that already exist (same symbol, timeframe, time).
* Incremental: resumes from the last stored bar minus a small overlap.
* Self-healing: if stored history starts later than `history_start` (for example after MT5's
  "Max bars in chart" limit was lifted), the older months are backfilled on the next pull.
* Honest: if the broker still has nothing older than a date after `history_start`, the pull
  says so in a warning instead of reporting a quiet "ok".
* Only closed candles are stored: the candle still forming is dropped.
* Audited: every timeframe pull writes a row to `ingestion_log`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import pandas as pd
from sqlalchemy import Engine, func, insert, select
from sqlalchemy.dialects import postgresql, sqlite

from xau.data.mt5_client import PriceSource, utcnow
from xau.db.models import Bar, IngestionLog
from xau.db.session import session_scope
from xau.settings import TIMEFRAME_MINUTES

INSERT_BATCH = 5_000
# How late the first stored bar may be and still count as "starts at history_start":
# covers a weekend plus a holiday at the very start of the range.
HISTORY_START_TOLERANCE = timedelta(days=4)


@dataclass
class PullResult:
    timeframe: str
    from_utc: datetime | None
    to_utc: datetime | None
    rows_received: int = 0
    rows_added: int = 0
    log_id: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def month_chunks(start: datetime, end: datetime) -> Iterator[tuple[datetime, datetime]]:
    """Yield [chunk_start, chunk_end) windows aligned to calendar months."""
    cur = start
    while cur < end:
        nxt = (cur.replace(day=1, hour=0, minute=0, second=0, microsecond=0) + timedelta(days=32)).replace(day=1)
        yield cur, min(nxt, end)
        cur = nxt


def drop_unclosed(df: pd.DataFrame, timeframe: str, now: datetime) -> pd.DataFrame:
    """Remove candles whose close time is in the future (still forming)."""
    if df.empty:
        return df
    tf = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    return df[df["time_utc"] + tf <= pd.Timestamp(now)]


def _as_utc(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:  # SQLite returns naive datetimes
        value = value.replace(tzinfo=UTC)
    return value


def stored_range(engine: Engine, symbol: str, timeframe: str) -> tuple[datetime | None, datetime | None]:
    """(first, last) stored bar time, or (None, None) when nothing is stored."""
    with session_scope(engine) as s:
        first, last = s.execute(
            select(func.min(Bar.time_utc), func.max(Bar.time_utc)).where(
                Bar.symbol == symbol, Bar.timeframe == timeframe)
        ).one()
    return _as_utc(first), _as_utc(last)


def last_stored_time(engine: Engine, symbol: str, timeframe: str) -> datetime | None:
    return stored_range(engine, symbol, timeframe)[1]


def _insert_ignore(engine: Engine):
    dialect = engine.dialect.name
    if dialect == "postgresql":
        return postgresql.insert(Bar).on_conflict_do_nothing(index_elements=["symbol", "timeframe", "time_utc"])
    if dialect == "sqlite":
        return sqlite.insert(Bar).on_conflict_do_nothing(index_elements=["symbol", "timeframe", "time_utc"])
    return insert(Bar).prefix_with("IGNORE")


def count_bars(engine: Engine, symbol: str, timeframe: str) -> int:
    with session_scope(engine) as s:
        return int(s.execute(select(func.count()).select_from(Bar).where(
            Bar.symbol == symbol, Bar.timeframe == timeframe)).scalar() or 0)


def store_bars(engine: Engine, symbol: str, timeframe: str, df: pd.DataFrame) -> int:
    """Insert bars, skipping duplicates. Returns the number of new rows (counted, not trusted
    from the driver's rowcount, which some drivers report as -1 for batched inserts)."""
    if df.empty:
        return 0
    before = count_bars(engine, symbol, timeframe)
    records = [
        {
            "symbol": symbol,
            "timeframe": timeframe,
            "time_utc": row.time_utc.to_pydatetime(),
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "tick_volume": int(row.tick_volume),
            "spread_points": int(row.spread_points),
        }
        for row in df.itertuples(index=False)
    ]
    with engine.begin() as conn:
        for i in range(0, len(records), INSERT_BATCH):
            conn.execute(_insert_ignore(engine), records[i : i + INSERT_BATCH])
    return count_bars(engine, symbol, timeframe) - before


def pull_windows(want_from: datetime, end: datetime, first: datetime | None, last: datetime | None,
                 overlap: timedelta) -> list[tuple[datetime, datetime]]:
    """Which time windows a pull must request.

    * Nothing stored: everything from `want_from` to `end`.
    * Stored history starts too late: backfill `want_from` up to the first stored bar.
    * Always: new bars from the last stored bar (minus an overlap) to `end`.
    """
    if first is None or last is None:
        return [(want_from, end)]
    windows = []
    if first > want_from + HISTORY_START_TOLERANCE:
        windows.append((want_from, min(first + overlap, end)))
    windows.append((last - overlap, end))
    return windows


def pull_timeframe(source: PriceSource, engine: Engine, symbol: str, timeframe: str,
                   history_start: date, overlap_bars: int = 3, end: datetime | None = None) -> PullResult:
    end = end or utcnow()
    want_from = datetime(history_start.year, history_start.month, history_start.day, tzinfo=UTC)
    overlap = timedelta(minutes=TIMEFRAME_MINUTES[timeframe] * overlap_bars)
    windows = pull_windows(want_from, end, *stored_range(engine, symbol, timeframe), overlap)

    result = PullResult(timeframe=timeframe, from_utc=windows[0][0], to_utc=end)
    with session_scope(engine) as s:
        log = IngestionLog(symbol=symbol, timeframe=timeframe, from_utc=result.from_utc, to_utc=end,
                           status="running")
        s.add(log)
        s.flush()
        result.log_id = log.id

    for w_start, w_end in windows:
        for c_start, c_end in month_chunks(w_start, w_end):
            try:
                df = drop_unclosed(source.rates_range(symbol, timeframe, c_start, c_end), timeframe, end)
                result.rows_received += len(df)
                result.rows_added += store_bars(engine, symbol, timeframe, df)
            except Exception as exc:  # keep going: one bad month must not lose the rest
                result.errors.append(f"{c_start:%Y-%m}: {exc}")

    first_after, _ = stored_range(engine, symbol, timeframe)
    if first_after is None:
        result.warnings.append("No bars stored for this timeframe: the broker sent nothing.")
    elif first_after > want_from + HISTORY_START_TOLERANCE:
        result.warnings.append(
            f"History starts {first_after:%Y-%m-%d}, later than history_start {history_start}. The broker sent "
            "nothing older: check MT5 'Max bars in chart' is Unlimited (then restart MT5), or move "
            "history_start later."
        )

    with session_scope(engine) as s:
        log = s.get(IngestionLog, result.log_id)
        log.rows_received = result.rows_received
        log.rows_added = result.rows_added
        log.finished_at = utcnow()
        log.status = "failed" if result.errors else ("warning" if result.warnings else "ok")
        log.message = "; ".join(result.errors + result.warnings) or None
    return result


def load_bars(engine: Engine, symbol: str, timeframe: str,
              start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
    """Read bars back as a DataFrame (floats, UTC index column)."""
    q = select(Bar.time_utc, Bar.open, Bar.high, Bar.low, Bar.close, Bar.tick_volume, Bar.spread_points).where(
        Bar.symbol == symbol, Bar.timeframe == timeframe
    )
    if start is not None:
        q = q.where(Bar.time_utc >= start)
    if end is not None:
        q = q.where(Bar.time_utc < end)
    with engine.connect() as conn:
        df = pd.read_sql(q.order_by(Bar.time_utc), conn)
    if df.empty:
        return df
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df
