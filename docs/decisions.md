# Engineering decision log

Newest first. Trading-rule decisions live in the *XAU Strategy Master Spec v1* decision log.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-05 | ATR = simple 14-candle average of true range, as MT5's built-in ATR | Numbers match the ATR line on your MT5 chart (TradingView's Wilder smoothing reads differently) |
| 2026-12-05 | Sweep depth measured against the ATR at the previous candle's close; band edges (0.1 and 1.5 x ATR) inclusive | The sweep candle's own size must not change the ruler it is measured with |
| 2026-12-05 | First candle that closes beyond a pool = "broken"; wick beyond 1.5 x ATR with close inside = "overrun"; poke under 0.1 x ATR decides nothing | Each pool is used up once; tiny pokes are noise, not liquidity taken |
| 2026-12-05 | Swing tie rule: strictly beyond the N candles on the left, equal allowed on the right | A flat double top inside the window is one swing, not two |
| 2026-12-05 | Swing pools live 96 candles (`pool_lookback_bars`); equal highs/lows need no price beyond them in between | Starting dial: one day on M15, eight hours on M5; older swings are covered by PDH/PDL |
| 2026-12-05 | Sessions defined in each market's own clock (Europe/London, America/New_York) via the tz database; `tzdata` added | Handles daylight saving exactly, including the weeks the UK and US clocks disagree; Windows has no built-in tz database |
| 2026-12-05 | Trading day = broker day 00:00 UTC; Sunday-evening candles count toward Monday | Otherwise Monday's "previous day" is a two-hour Sunday stub instead of Friday |
| 2026-12-05 | No Asian range on H4 | An H4 candle opening at 04:00 runs to 08:00 and would mix London prices into the range |
| 2026-12-05 | Data window starts 2021-09-01 (`history_start`); build Sep 2021–Dec 2024, holdout Jan 2025 onward (about 63/37) | Exness XAUUSDm has one bar a day before mid-Aug 2021 (H1: 311 bars in 2020, every gap 23 h from 01:00); complete from 2022. Holdout stays at 30%+ of the data, as Pardo-style out-of-sample guidance asks |
| 2026-12-05 | Older rows stay in the database; checks and backtests read from `history_start` onward | Keep raw data, filter where it is used (like a Bronze layer) |
| 2026-12-05 | `xau data pull` backfills when stored history starts after `history_start`, and warns (`ingestion_log.status = warning`) when the broker has nothing older | The first pull stopped at MT5's 100,000-bar cap (M15 from Sep 2022, M5 from Jul 2025) yet reported "ok"; lifting the cap could not fill the gap because the pull only moved forward |
| 2026-12-05 | Config refuses a `testing.build_period` that starts before `data.history_start` | The two dates must agree; a mismatch would backtest on data we never pulled |
| 2026-12-05 | MT5 "Max bars in chart" must be Unlimited (restart MT5 after changing) | Python receives only as many bars as this setting allows |
| 2026-12-03 | Gap check: a weekday gap over 6 hours (`critical_gap_hours`) fails; Christmas Day and New Year's Day are treated as holidays | A whole missing trading day is about 24 hours, so a "more than a day" rule would miss it |
| 2026-12-03 | Inserted-row counts are measured by counting rows, not taken from the database driver | Some drivers report -1 for batched inserts |
| 2026-12-03 | Quality results stored as JSON on the latest `ingestion_log` row per timeframe | One audit trail for each pull and its checks |
| 2026-12-03 | Market entries fill at the next candle's open | Earliest realistic execution; avoids optimistic fills |
| 2026-12-03 | Stop assumed hit first when stop and target fall in the same candle | Pessimistic by default |
| 2026-12-03 | Swings usable only once confirmed (N candles later) | Prevents look-ahead profits |
| 2026-12-03 | Screenshots stored as files; database keeps the path | Small database, easy browsing |
| 2026-12-03 | PostgreSQL, local now, Neon free tier later | Relational data and SQL analysis; the move is one `.env` line |
| 2026-12-03 | MetaTrader5 Python package for data | Official library; same source as the forward test |
| 2026-12-03 | Vercel only for a later dashboard | It can't run MT5 or long backtests |
