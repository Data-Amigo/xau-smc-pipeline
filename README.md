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
copy .env.example .env          # then edit DATABASE_URL (and MT5_TERMINAL_PATH if needed)
```

Create the database once (psql or pgAdmin):

```sql
CREATE DATABASE xau;
```

Then:

```powershell
xau config check                # validates config + .env
xau db upgrade                  # creates the tables
xau data pull                   # MT5 must be open; pulls H4, H1, M15, M5 from 2020-01-01
xau data check                  # 8 quality checks, results saved to ingestion_log
xau data summary                # bars stored per timeframe
```

`xau data pull` is safe to run any time: it only adds bars it doesn't have yet.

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
