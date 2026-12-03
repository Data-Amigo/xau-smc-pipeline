# Engineering decision log

Newest first. Trading-rule decisions live in the *XAU Strategy Master Spec v1* decision log.

| Date | Decision | Reason |
|---|---|---|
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
