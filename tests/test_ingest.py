from datetime import UTC, date, datetime

import pandas as pd
from sqlalchemy import select

from xau.data.ingest import drop_unclosed, load_bars, month_chunks, pull_timeframe
from xau.db.models import IngestionLog
from xau.db.session import session_scope

START = date(2024, 1, 1)
END = datetime(2024, 3, 1, tzinfo=UTC)


def test_month_chunks_cover_range_without_overlap():
    chunks = list(month_chunks(datetime(2024, 1, 15, tzinfo=UTC), datetime(2024, 3, 10, tzinfo=UTC)))
    assert chunks[0] == (datetime(2024, 1, 15, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC))
    assert chunks[-1] == (datetime(2024, 3, 1, tzinfo=UTC), datetime(2024, 3, 10, tzinfo=UTC))
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False))


def test_forming_candle_is_dropped():
    df = pd.DataFrame({"time_utc": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 11:00"], utc=True)})
    now = datetime(2024, 1, 2, 11, 30, tzinfo=UTC)          # the 11:00 H1 candle is still forming
    assert list(drop_unclosed(df, "H1", now)["time_utc"].dt.hour) == [10]


def test_full_pull_stores_every_bar(engine, fake_mt5):
    r = pull_timeframe(fake_mt5, engine, "XAUUSDm", "H1", START, end=END)
    expected = len(fake_mt5.frames["H1"])
    assert r.ok and r.rows_received == expected and r.rows_added == expected
    assert len(load_bars(engine, "XAUUSDm", "H1")) == expected


def test_second_pull_adds_nothing(engine, fake_mt5):
    pull_timeframe(fake_mt5, engine, "XAUUSDm", "M15", START, end=END)
    again = pull_timeframe(fake_mt5, engine, "XAUUSDm", "M15", START, end=END)
    assert again.rows_added == 0
    assert again.from_utc > datetime(2024, 2, 28, tzinfo=UTC)        # incremental: resumed near the end


def test_incremental_pull_adds_only_new_bars(engine, fake_mt5):
    pull_timeframe(fake_mt5, engine, "XAUUSDm", "H1", START, end=datetime(2024, 2, 1, tzinfo=UTC))
    before = len(load_bars(engine, "XAUUSDm", "H1"))
    r = pull_timeframe(fake_mt5, engine, "XAUUSDm", "H1", START, end=END)
    after = len(load_bars(engine, "XAUUSDm", "H1"))
    assert after == len(fake_mt5.frames["H1"]) and r.rows_added == after - before


def test_failed_month_is_logged_and_others_still_load(engine, fake_mt5):
    fake_mt5.fail_month = "2024-01"
    r = pull_timeframe(fake_mt5, engine, "XAUUSDm", "H4", START, end=END)
    assert not r.ok and "2024-01" in r.errors[0]
    stored = load_bars(engine, "XAUUSDm", "H4")
    assert stored["time_utc"].min() >= pd.Timestamp("2024-02-01", tz="UTC")
    with session_scope(engine) as s:
        log = s.execute(select(IngestionLog)).scalar_one()
        assert log.status == "failed" and "simulated MT5 failure" in log.message


def test_prices_round_trip_exactly(engine, fake_mt5):
    pull_timeframe(fake_mt5, engine, "XAUUSDm", "H4", START, end=END)
    stored = load_bars(engine, "XAUUSDm", "H4").set_index("time_utc")
    src = fake_mt5.frames["H4"].set_index("time_utc")
    pd.testing.assert_frame_equal(stored[["open", "high", "low", "close"]], src[["open", "high", "low", "close"]],
                                  check_dtype=False, check_index_type=False, check_names=False)
