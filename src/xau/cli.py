"""The `xau` command line. Run `xau --help` to see everything."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from pathlib import Path

import typer
from sqlalchemy import desc, func, select

from xau.settings import get_config, get_env

app = typer.Typer(help="Project XAU: data, backtest and forward-test pipeline for XAUUSD.", no_args_is_help=True)
config_app = typer.Typer(help="Strategy config.", no_args_is_help=True)
db_app = typer.Typer(help="Database.", no_args_is_help=True)
data_app = typer.Typer(help="Price data from MT5.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(db_app, name="db")
app.add_typer(data_app, name="data")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tfs(value: str | None) -> list[str]:
    cfg = get_config()
    return [t.strip().upper() for t in value.split(",")] if value else list(cfg.data.timeframes)


# ------------------------------------------------------------------ config
@config_app.command("check")
def config_check() -> None:
    """Validate strategy_config.yaml and .env, then show the key settings."""
    env = get_env()
    cfg = get_config()
    a = cfg.account
    typer.echo(f"Config OK: {env.xau_config_path}")
    typer.echo(f"  Symbol            {cfg.instrument.symbol} (contract {cfg.instrument.contract_size_oz:g} oz/lot)")
    risk = f"{a.risk_percent}%" if a.risk_mode == "percent" else f"${a.risk_fixed_usd}"
    typer.echo(f"  Account           ${a.starting_balance:,.2f}, risk {risk} per trade, sizing '{a.sizing_mode}'")
    typer.echo(f"  Variants enabled  {', '.join(k for k, v in cfg.strategies.items() if v.get('enabled'))}")
    typer.echo(f"  Data              {', '.join(cfg.data.timeframes)} from {cfg.data.history_start}")
    typer.echo(f"  Server offset     UTC{env.server_utc_offset_hours:+g}h")


# ------------------------------------------------------------------ db
@db_app.command("ping")
def db_ping() -> None:
    """Check the database connection."""
    from xau.db.session import ping

    typer.echo(ping())


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Create or update all tables (runs Alembic migrations)."""
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    command.upgrade(cfg, "head")
    typer.echo("Database is up to date.")


# ------------------------------------------------------------------ data
@data_app.command("pull")
def data_pull(
    tf: str = typer.Option(None, help="Comma-separated timeframes, e.g. H4,H1,M15,M5. Default: from config."),
    since: str = typer.Option(None, "--from", help="Start date YYYY-MM-DD. Default: data.history_start in config."),
) -> None:
    """Pull closed bars from the running MT5 terminal into the database."""
    from xau.data.ingest import pull_timeframe
    from xau.data.mt5_client import MT5Client
    from xau.db.session import get_engine

    env, cfg = get_env(), get_config()
    start = date.fromisoformat(since) if since else cfg.data.history_start
    client = MT5Client(env.server_utc_offset_hours, env.mt5_terminal_path, env.mt5_login, env.mt5_password,
                       env.mt5_server)
    client.connect()
    try:
        meta = client.symbol_meta(cfg.instrument.symbol)
        typer.echo(f"Connected. {meta.symbol}: {meta.digits} digits, point {meta.point}, "
                   f"contract {meta.contract_size:g}")
        if abs(meta.contract_size - cfg.instrument.contract_size_oz) > 1e-9:
            typer.secho(f"  Note: broker contract size {meta.contract_size:g} differs from config "
                        f"{cfg.instrument.contract_size_oz:g}.", fg=typer.colors.YELLOW)
        engine = get_engine()
        failed = False
        for t in _tfs(tf):
            r = pull_timeframe(client, engine, cfg.instrument.symbol, t, start, cfg.data.overlap_bars)
            status = "FAILED" if not r.ok else ("warning" if r.warnings else "ok")
            typer.echo(f"  {t:>4}: received {r.rows_received:>8,}, new {r.rows_added:>8,}  [{status}]")
            for e in r.errors:
                typer.secho(f"        {e}", fg=typer.colors.RED)
            for w in r.warnings:
                typer.secho(f"        {w}", fg=typer.colors.YELLOW)
            failed |= not r.ok
    finally:
        client.shutdown()
    typer.echo("Next: run `xau data check`.")
    raise typer.Exit(code=1 if failed else 0)


@data_app.command("check")
def data_check(tf: str = typer.Option(None, help="Comma-separated timeframes. Default: from config.")) -> None:
    """Run the data-quality checks and store the results in ingestion_log."""
    from xau.data.ingest import load_bars
    from xau.data.quality import run_checks
    from xau.db.models import IngestionLog
    from xau.db.session import get_engine, session_scope

    cfg = get_config()
    engine = get_engine()
    symbol = cfg.instrument.symbol
    tfs = _tfs(tf)
    # Only the data we use: rows older than history_start stay stored (raw) but are not checked.
    start = datetime.combine(cfg.data.history_start, time.min, tzinfo=UTC)
    typer.echo(f"Checking bars from {start:%Y-%m-%d} (data.history_start) onward.")
    m5 = load_bars(engine, symbol, "M5", start=start) if "H1" in tfs else None
    all_ok = True
    for t in tfs:
        df = m5 if (t == "M5" and m5 is not None) else load_bars(engine, symbol, t, start=start)
        rep = run_checks(df, symbol, t, cfg.quality, m5=m5)
        all_ok &= rep.passed
        colour = typer.colors.GREEN if rep.passed else typer.colors.RED
        typer.secho(f"\n{t}: {rep.rows:,} bars, {rep.first_bar} -> {rep.last_bar}  "
                    f"[{'PASS' if rep.passed else 'FAIL'}, {rep.warnings} warnings]", fg=colour, bold=True)
        for c in rep.checks:
            mark = "ok  " if c.passed else ("FAIL" if c.severity == "critical" else "warn")
            typer.echo(f"  {mark} {c.name:<16} {c.summary}")
        with session_scope(engine) as s:
            log = s.execute(select(IngestionLog).where(IngestionLog.symbol == symbol, IngestionLog.timeframe == t)
                            .order_by(desc(IngestionLog.id)).limit(1)).scalar_one_or_none()
            if log is None:
                log = IngestionLog(symbol=symbol, timeframe=t, status="check")
                s.add(log)
            log.quality = rep.to_dict()
    typer.echo("\nAll critical checks passed." if all_ok else "\nSome critical checks failed: see above.")
    raise typer.Exit(code=0 if all_ok else 1)


@app.command("scan")
def scan_cmd(
    tf: str = typer.Option("M15,M5", help="Comma-separated timeframes."),
    since: str = typer.Option(None, "--from", help="Start date YYYY-MM-DD. Default: data.history_start."),
    until: str = typer.Option(None, "--to", help="End date YYYY-MM-DD (exclusive). Default: latest bar."),
) -> None:
    """Run the detectors (ATR, sessions, swings, liquidity pools, sweeps) on stored bars.
    Prints a summary and writes every sweep to data_out/ as CSV, to check against the MT5 chart."""
    import pandas as pd

    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.engine.scan import scan

    cfg = get_config()
    engine = get_engine()
    start = datetime.combine(date.fromisoformat(since) if since else cfg.data.history_start, time.min, tzinfo=UTC)
    end = datetime.combine(date.fromisoformat(until), time.min, tzinfo=UTC) if until else None
    warmup = start - pd.Timedelta(days=7)          # ATR and swings need history before the first reported day
    out_dir = REPO_ROOT / "data_out"
    out_dir.mkdir(exist_ok=True)
    for t in _tfs(tf):
        bars = load_bars(engine, cfg.instrument.symbol, t, start=warmup, end=end)
        if bars.empty:
            typer.secho(f"{t}: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
            continue
        res = scan(bars, t, cfg)
        pools = res.pools[res.pools["known_at"] >= pd.Timestamp(start)]
        sweeps = res.sweeps[res.sweeps["time_utc"] >= pd.Timestamp(start)]
        typer.secho(f"\n{t}: {len(bars):,} bars, {len(res.swings):,} swings, {len(pools):,} liquidity pools, "
                    f"{len(sweeps):,} sweeps", bold=True)
        table = (pools.groupby(["kind", "outcome"]).size().unstack(fill_value=0)
                 .reindex(columns=["swept", "broken", "overrun", "expired", "open"], fill_value=0))
        typer.echo(table.to_string())
        if not sweeps.empty:
            by_session = sweeps["session"].fillna("outside").value_counts().to_dict()
            typer.echo("Sweeps by session: " + ", ".join(f"{k} {v:,}" for k, v in by_session.items()))
            name = f"sweeps_{t}_{start:%Y%m%d}_{(end or bars['time_utc'].iloc[-1]):%Y%m%d}.csv"
            cols = ["time_eat", "time_utc", "session", "kind", "direction", "level", "extreme", "close",
                    "depth", "atr_ref", "depth_atr"]
            csv = sweeps[cols].copy()
            csv["time_eat"] = csv["time_eat"].dt.strftime("%Y-%m-%d %H:%M")
            csv["time_utc"] = csv["time_utc"].dt.strftime("%Y-%m-%d %H:%M")
            csv.round({"depth": 3, "atr_ref": 3, "depth_atr": 3}).to_csv(out_dir / name, index=False)
            typer.echo(f"Saved {out_dir / name}")
    typer.echo("\nMT5 charts on Exness show server time = UTC: use the time_utc column to find a candle.")


@data_app.command("summary")
def data_summary() -> None:
    """Show how many bars are stored per timeframe."""
    from xau.db.models import Bar
    from xau.db.session import get_engine, session_scope

    with session_scope(get_engine()) as s:
        rows = s.execute(select(Bar.symbol, Bar.timeframe, func.count(), func.min(Bar.time_utc),
                                func.max(Bar.time_utc)).group_by(Bar.symbol, Bar.timeframe)).all()
    if not rows:
        typer.echo("No bars stored yet. Run `xau data pull`.")
    for sym, t, n, lo, hi in rows:
        typer.echo(f"{sym} {t:>4}: {n:>9,} bars  {lo} -> {hi}")


if __name__ == "__main__":
    app()
