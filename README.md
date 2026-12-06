# xau-smc-pipeline

Data, backtest and forward-test pipeline for Smart Money Concepts liquidity-sweep strategies on XAUUSD.

- **What the strategies do:** *XAU Strategy Master Spec v1* (strategy variants A1, A2, B1, B2)
- **How the system is built:** [`docs/XAU_Technical_Design_v0.1.pdf`](docs/XAU_Technical_Design_v0.1.pdf)
- **Every setting** (balance, risk, dials): [`config/strategy_config.yaml`](config/strategy_config.yaml). Nothing is hard-coded.

## Status

| Milestone | Status |
|---|---|
| M0 Repo and setup | Done |
| M1 Data layer (MT5 pull, PostgreSQL, quality checks) | Done, waiting for first real pull |
| M2 Engine detectors | Next |
| M3 Backtester, M4 Evaluation, M5 Forward test, M6 Hosting | Planned |

## Setup (Windows, PowerShell)

Needs Python 3.11+, PostgreSQL, and MetaTrader 5 logged in to your demo account.

```powershell
git clone https://github.com/<your-account>/xau-smc-pipeline.git
cd xau-smc-pipeline
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# one-time: creates .env only if it does not exist yet (never overwrites your edits)
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# then edit .env: DATABASE_URL (and MT5_TERMINAL_PATH if needed)
```

Create the database once (psql or pgAdmin):

```sql
CREATE DATABASE xau;
```

Then (and every time you work on the project, after activating `.venv`):

```powershell
xau config check                # validates config + .env
xau db upgrade                  # creates the tables
xau data pull                   # MT5 must be open; pulls H4, H1, M15, M5 from data.history_start (2021-09-01)
xau data check                  # 8 quality checks on bars from history_start, saved to ingestion_log
xau data summary                # bars stored per timeframe
xau scan --from 2024-01-01 --charts 10   # all detectors on M15 + M5 -> data_out/setups_*.csv + 10 chart images
xau funnel                      # trade candidates per strategy per month, spec rules vs relaxations (counts only)
xau backtest                    # D1-D3 on the build period (or --variant A1): R, $ per sizing mode, random baseline
xau study                       # signal study: moves after each breakout (no stops/costs) vs random, M15 + H1
```

`xau data pull` is safe to run any time: it only adds bars it doesn't have yet. If stored history starts later
than `history_start` (for example while MT5's "Max bars in chart" was limited), the next pull fills in the older
months, and it warns if the broker has nothing older.

Run all project commands from inside the `xau-smc-pipeline` folder (that's where `.env` and `config/` live).

MT5 setting: Tools → Options → Charts → **Max bars in chart = Unlimited**, then close and reopen MT5. With the
default (100,000) Python only receives the last 100,000 bars per timeframe. `python scripts/diag_history.py`
shows the setting MT5 is actually using and how deep the history goes.

## Tests

```powershell
pytest              # runs on an in-memory SQLite database with a simulated MT5
```

To run the data tests against PostgreSQL as well, set `TEST_DATABASE_URL` to an empty test database.

## Layout

```
config/       strategy_config.yaml
migrations/   Alembic database migrations
src/xau/      cli, settings, db/, data/ (M1); engine/, strategies/, backtest/, live/ (later milestones)
tests/        unit tests and the fake MT5 used by them
docs/         technical design, spec charts, decision log
```
