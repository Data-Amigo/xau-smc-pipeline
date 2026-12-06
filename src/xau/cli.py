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
    charts: int = typer.Option(0, help="Also save this many chart images of confirmed setups per timeframe."),
) -> None:
    """Run every detector on stored bars: liquidity pools, sweeps, MSS with displacement, FVGs, H4 bias.
    Prints a summary, writes one row per sweep (with how far it got) to data_out/ as CSV and,
    with --charts N, chart images of N confirmed setups spread across the period."""
    import pandas as pd

    from xau.charts import pick_for_review, plot_setup
    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.engine.scan import scan

    cfg = get_config()
    engine = get_engine()
    start = datetime.combine(date.fromisoformat(since) if since else cfg.data.history_start, time.min, tzinfo=UTC)
    end = datetime.combine(date.fromisoformat(until), time.min, tzinfo=UTC) if until else None
    warmup = start - pd.Timedelta(days=7)          # ATR and swings need history before the first reported day
    h4 = load_bars(engine, cfg.instrument.symbol, "H4", start=start - pd.Timedelta(days=60), end=end)
    if h4.empty:
        typer.secho("No H4 bars stored: H4 bias and premium/discount will be blank.", fg=typer.colors.YELLOW)
    out_dir = REPO_ROOT / "data_out"
    out_dir.mkdir(exist_ok=True)
    for t in _tfs(tf):
        bars = load_bars(engine, cfg.instrument.symbol, t, start=warmup, end=end)
        if bars.empty:
            typer.secho(f"{t}: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
            continue
        res = scan(bars, t, cfg, h4=h4)
        pools = res.pools[res.pools["known_at"] >= pd.Timestamp(start)]
        setups = res.setups[res.setups["sweep_time_utc"] >= pd.Timestamp(start)] if not res.setups.empty else res.setups
        typer.secho(f"\n{t}: {len(bars):,} bars, {len(res.swings):,} swings, {len(pools):,} liquidity pools, "
                    f"{len(setups):,} sweeps", bold=True)
        table = (pools.groupby(["kind", "outcome"]).size().unstack(fill_value=0)
                 .reindex(columns=["swept", "broken", "overrun", "expired", "open"], fill_value=0))
        typer.echo(table.to_string())
        if setups.empty:
            continue
        status = setups["status"].value_counts()
        confirmed = setups[setups["status"] == "confirmed"]
        typer.echo("What happened after each sweep: " + ", ".join(f"{k} {v:,}" for k, v in status.items()))
        typer.echo(f"Confirmed setups: {len(confirmed):,} ({confirmed['fvg_mid'].notna().sum():,} left an FVG); "
                   "in London/New York: "
                   f"{confirmed['mss_session'].isin(['london', 'new_york']).sum():,}")
        last = end or bars["time_utc"].iloc[-1]
        name = f"setups_{t}_{start:%Y%m%d}_{last:%Y%m%d}.csv"
        csv = setups.drop(columns=["sweep_id", "sweep_idx", "sweep_origin_time", "mss_swing_idx", "mss_idx",
                                   "disp_idx", "fvg_known_idx", "final_idx", "mss_known_at"], errors="ignore").copy()
        for col in ("sweep_time_eat", "sweep_time_utc", "mss_time_eat"):
            csv[col] = pd.to_datetime(csv[col]).dt.strftime("%Y-%m-%d %H:%M")
        csv.round(3).to_csv(out_dir / name, index=False)
        typer.echo(f"Saved {out_dir / name}")
        if charts:
            chart_dir = out_dir / "charts"
            picks = pick_for_review(setups, charts)
            for _, row in picks.iterrows():
                when = pd.Timestamp(row["sweep_time_utc"])
                plot_setup(res.bars, row, chart_dir / f"{t}_{when:%Y%m%d_%H%M}_{row['sweep_kind']}.png", t)
            typer.echo(f"Saved {len(picks)} chart(s) to {chart_dir}")
    typer.echo("\nMT5 charts on Exness show server time = UTC: use the sweep_time_utc column to find a candle.")


@app.command("funnel")
def funnel_cmd(
    since: str = typer.Option(None, "--from", help="Start date YYYY-MM-DD. Default: data.history_start."),
    until: str = typer.Option(None, "--to", help="End date YYYY-MM-DD (exclusive). Default: latest bar."),
) -> None:
    """How many trade candidates each strategy gets per month, under the spec rules and under each
    candidate relaxation. Counts only: no trade results are computed, so choosing rules here cannot
    be shaped by profit and loss."""
    import pandas as pd

    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.engine.scan import scan
    from xau.strategy.candidates import VARIANT_TIMEFRAME, Rules, candidates, monthly_counts

    cfg = get_config()
    engine = get_engine()
    start = datetime.combine(date.fromisoformat(since) if since else cfg.data.history_start, time.min, tzinfo=UTC)
    end = datetime.combine(date.fromisoformat(until), time.min, tzinfo=UTC) if until else None
    sym = cfg.instrument.symbol
    h4 = load_bars(engine, sym, "H4", start=start - pd.Timedelta(days=60), end=end)
    bars = {t: load_bars(engine, sym, t, start=start - pd.Timedelta(days=7), end=end) for t in ("M15", "M5")}
    if any(b.empty for b in bars.values()) or h4.empty:
        typer.secho("Need M15, M5 and H4 bars. Run `xau data pull`.", fg=typer.colors.RED)
        raise typer.Exit(1)
    last = min(b["time_utc"].iloc[-1] for b in bars.values())
    t0, t1 = pd.Timestamp(start), pd.Timestamp(last)
    n_months = len(pd.period_range(t0.tz_convert(None), t1.tz_convert(None), freq="M"))

    buffers = {"wick": cfg.definitions.invalidation_buffer_atr, "stop": 0.2}
    typer.echo("Scanning (twice per timeframe, once per invalidation rule)...")
    setups = {}
    for key, buf in buffers.items():
        for t, b in bars.items():
            res = scan(b, t, cfg, h4=h4, invalidation_buffer_atr=buf)
            s_ = res.setups
            setups[(key, t)] = s_[(s_["sweep_time_utc"] >= t0) & (s_["sweep_time_utc"] <= t1)]

    rule_sets = [
        ("1 spec", "wick", Rules()),
        ("2 premium/discount recorded, not required", "wick", Rules(require_location=False)),
        ("3 cancel only past the stop (0.2 x ATR)", "stop", Rules()),
        ("4 sweep may be earlier, MSS in London/NY", "wick", Rules(sweep_in_killzone=False)),
        ("5 all of the above", "stop", Rules(require_location=False, sweep_in_killzone=False)),
    ]
    rows, monthly = [], {}
    for variant, tf_ in VARIANT_TIMEFRAME.items():
        for label, inv, rules in rule_sets:
            if variant.startswith("B") and label.startswith("2"):
                continue                                    # Strategy B has no location rule
            c = candidates(setups[(inv, tf_)], variant, rules)
            per = monthly_counts(c, t0, t1)
            monthly[(variant, label)] = per
            rows.append({"strategy": variant, "rules": label, "total": len(c),
                         "per month": round(len(c) / n_months, 1), "per year": round(12 * len(c) / n_months),
                         "months with 3+": f"{(per >= 3).mean():.0%}"})
    table = pd.DataFrame(rows)
    typer.secho(f"\nTrade candidates {t0:%Y-%m-%d} -> {t1:%Y-%m-%d} ({n_months} months). "
                "Counts only, no results.", bold=True)
    typer.echo("Target: 3-4 a month (36-48 a year).\n")
    typer.echo(table.to_string(index=False))

    by_year = pd.DataFrame({f"{v} ({lbl[0]})": per.groupby(per.index.year).sum()
                            for (v, lbl), per in monthly.items() if lbl[0] in ("1", "5")})
    typer.echo("\nPer calendar year (rule set 1 = spec, 5 = all relaxations):")
    typer.echo(by_year.T.to_string())
    out = REPO_ROOT / "data_out" / "funnel_months.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame({f"{v} | {lbl}": per for (v, lbl), per in monthly.items()}).to_csv(out)
    typer.echo(f"\nMonthly counts saved to {out}")
    typer.echo("Not applied yet: high-impact news filter, stop-distance skip (0.5-3 x ATR); both remove a few more.")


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
