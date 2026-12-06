"""The `xau` command line. Run `xau --help` to see everything."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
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
    from xau.strategy.candidates import VARIANT_TIMEFRAME, Rules, breakout_candidates, candidates, monthly_counts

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
    setups, breakout_frames = {}, {}
    for key, buf in buffers.items():
        for t, b in bars.items():
            res = scan(b, t, cfg, h4=h4, invalidation_buffer_atr=buf)
            s_ = res.setups
            setups[(key, t)] = s_[(s_["sweep_time_utc"] >= t0) & (s_["sweep_time_utc"] <= t1)]
            if key == "wick":
                bo = res.breakouts
                breakout_frames[t] = bo[(bo["time_utc"] >= t0) & (bo["time_utc"] <= t1)]

    rule_sets = [
        ("1 spec", "wick", Rules()),
        ("2 premium/discount recorded, not required", "wick", Rules(require_location=False)),
        ("3 cancel only past the stop (0.2 x ATR)", "stop", Rules()),
        ("4 sweep may be earlier, MSS in London/NY", "wick", Rules(sweep_in_killzone=False)),
        ("5 all of the above", "stop", Rules(require_location=False, sweep_in_killzone=False)),
    ]
    rows, monthly = [], {}
    breakouts = breakout_frames
    for variant, tf_ in VARIANT_TIMEFRAME.items():
        if cfg.strategies.get(variant, {}).get("family") == "breakout":
            c = breakout_candidates(breakouts[tf_], cfg.strategies[variant])
            per = monthly_counts(c, t0, t1)
            monthly[(variant, "1 spec")] = per
            rows.append({"strategy": variant, "rules": f"1 spec (body >= {cfg.strategies[variant]['break_body_atr']} ATR)",
                         "total": len(c), "per month": round(len(c) / n_months, 1),
                         "per year": round(12 * len(c) / n_months), "months with 3+": f"{(per >= 3).mean():.0%}"})
            continue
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


@app.command("backtest")
def backtest_cmd(
    variant: str = typer.Option("D1,D2,D3", help="Comma-separated variants (enabled ones in config)."),
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Spend the holdout: only once rules are frozen."),
    runs: int = typer.Option(None, help="Random baseline runs. Default: testing.random_baseline_runs."),
    no_store: bool = typer.Option(False, "--no-store", help="Do not save the run to the database."),
) -> None:
    """Backtest the strategy variants: trades in R, dollars on the configured account under each sizing
    mode, the random-entry baseline and the spec pass criteria. Saves the run to the database,
    trades to data_out/backtest/*.csv and the equity curve as an image."""
    from xau.backtest.runner import HoldoutLocked, period_bounds, run_backtest
    from xau.charts import plot_equity_r
    from xau.db.session import get_engine

    cfg = get_config()
    names = [v.strip().upper() for v in variant.split(",") if v.strip()]
    off = [v for v in names if not cfg.strategies.get(v, {}).get("enabled", False)]
    if off:
        typer.secho(f"Not enabled in config: {', '.join(off)} (Strategy B is parked).", fg=typer.colors.RED)
        raise typer.Exit(1)
    try:
        period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    typer.echo(f"Running {', '.join(names)} on the {period} period (scan + {runs or cfg.testing['random_baseline_runs']}"
               " random runs per variant; a few minutes)...")
    try:
        res = run_backtest(cfg, get_engine(), names, period, open_holdout, runs, REPO_ROOT, store=not no_store)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    acc = cfg.account
    risk = f"{acc.risk_percent}%" if acc.risk_mode == "percent" else f"${acc.risk_fixed_usd}"
    spread = "from data" if cfg.costs.spread_usd == "from_data" else f"${cfg.costs.spread_usd}"
    typer.secho(f"\nBacktest · {period} {res.start:%Y-%m-%d} -> {res.end:%Y-%m-%d} ({res.months} months) · "
                f"${acc.starting_balance:g} at {risk} · spread {spread}, slippage ${cfg.costs.slippage_usd}", bold=True)
    out_dir = REPO_ROOT / "data_out" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    for vr in res.variants:
        m = vr.metrics
        typer.secho(f"\n{vr.variant}: {m['candidates']} candidates -> {m['trades']} trades "
                    f"({m['per_month']}/month)" + (f"  [run {vr.run_id}]" if vr.run_id else ""), bold=True)
        if m["skipped"]:
            typer.echo("  not taken: " + ", ".join(f"{k} {v}" for k, v in m["skipped"].items()))
        if not m["trades"]:
            continue
        pf = m["profit_factor"]
        typer.echo(f"  win rate {m['win_rate']:.0%} · avg win {m['avg_win_r']:+.2f}R · avg loss {m['avg_loss_r']:+.2f}R"
                   f" · expectancy {m['expectancy_r']:+.3f}R · total {m['total_r']:+.1f}R"
                   f" · profit factor {pf if pf is not None else 'n/a'}")
        typer.echo(f"  max drawdown {m['max_drawdown_r']:.1f}R · longest losing streak {m['longest_losing_streak']}"
                   f" · exits {m['exit_reasons']}")
        for side, d in m["by_direction"].items():
            typer.echo(f"  {side:5}: {int(d['count'])} trades, {d['mean']:+.3f}R avg, {d['sum']:+.1f}R total")
        loc = " · ".join(f"{k} {int(v['count'])} trades {v['mean']:+.3f}R" for k, v in m["by_h4_location"].items())
        typer.echo(f"  H4 location (recorded, not required): {loc}")
        labels = {"h4_aligned": "H4 bias aligned (recorded, not required)", "level_group": "level type",
                  "retested": "came back to the level after entry (diagnostic only, not a filter)",
                  "session": "session", "weekday": "weekday"}
        for col, groups in m.get("breakdowns", {}).items():
            txt = " · ".join(f"{k} {int(v['count'])} trades {v['mean']:+.3f}R" for k, v in groups.items())
            typer.echo(f"  {labels.get(col, col)}: {txt}")
        if m.get("averages"):
            typer.echo("  averages: " + ", ".join(f"{k} {v}" for k, v in m["averages"].items()))
        if vr.baseline.size:
            typer.echo(f"  random baseline ({vr.baseline.size} runs): beats {vr.baseline_pct}% of them "
                       f"(random mean {vr.baseline.mean():+.3f}R, 95th percentile {np.percentile(vr.baseline, 95):+.3f}R)")
        for mode, a in vr.accounts.items():
            extra = f", breaker would trip {a['breaker_tripped'][:10]}" if a["breaker_tripped"] else ""
            typer.echo(f"  ${a['start_balance']:g} {mode:8}: end ${a['end_balance']:,.2f} ({a['return_pct']:+.1f}%), "
                       f"max DD {a['max_drawdown_pct']:.1f}%, {a['trades_sized']} sized / {a['trades_skipped']} skipped"
                       f"{', avg risk ' + str(a['avg_risk_pct']) + '%' if a['avg_risk_pct'] else ''}{extra}")
        by_year = " · ".join(f"{y}: {int(d['count'])} trades {d['sum']:+.1f}R" for y, d in m["by_year"].items())
        typer.echo(f"  by year: {by_year}")
        marks = "  ".join(("[x] " if ok else "[ ] ") + k for k, ok in vr.verdict["checks"].items())
        verdict = "PASSED" if vr.verdict["passed"] else "NOT PASSED"
        typer.secho(f"  pass criteria: {marks}  ->  {verdict}",
                    fg=typer.colors.GREEN if vr.verdict["passed"] else typer.colors.YELLOW)
        vr.trades.to_csv(out_dir / f"trades_{vr.variant}_{period}.csv", index=False)
    curves = {vr.variant: vr.trades[vr.trades["status"] == "taken"] for vr in res.variants}
    img = plot_equity_r(curves, out_dir / f"equity_R_{period}.png",
                        f"Cumulative R · {period} {res.start:%b %Y} - {res.end:%b %Y}")
    typer.echo(f"\nSaved trades CSVs and {img}")


@app.command("study")
def study_cmd(
    tf: str = typer.Option("M15,H1", help="Comma-separated timeframes to study."),
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Only once rules are frozen."),
) -> None:
    """Signal study for Strategy D breakouts: no stops, no targets, no costs. How far price moves in
    the break direction after 15m ... 4h and by the session end, the edge ratio (MFE / MAE), and the
    same for random candles. Saves per-signal data, a summary and a chart to data_out/study/."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_signal_study
    from xau.data.ingest import load_bars
    from xau.data.quality import infer_point
    from xau.db.session import get_engine
    from xau.engine.scan import scan
    from xau.engine.sessions import window_end_index
    from xau.research.signal_study import (
        GROUPS,
        breakdowns,
        cost_hurdle_atr,
        excursion_percentiles,
        measure,
        random_signals,
        summarize,
    )
    from xau.settings import TIMEFRAME_MINUTES
    from xau.strategy.candidates import breakout_candidates

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    engine = get_engine()
    sym = cfg.instrument.symbol
    base = cfg.strategies["D1"]                      # widest set: body >= 0.8 ATR; D2 / D3 show as body groups
    h4 = load_bars(engine, sym, "H4", start=start - pd.Timedelta(days=60), end=end + pd.Timedelta(days=3))
    out_dir = REPO_ROOT / "data_out" / "study"
    out_dir.mkdir(parents=True, exist_ok=True)
    typer.secho(f"Signal study · Strategy D breakouts · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · "
                "no stops, targets or costs", bold=True)
    labels = {"15": "15m", "30": "30m", "60": "1h", "120": "2h", "240": "4h", "session_end": "session end"}
    for t in _tfs(tf):
        bars = load_bars(engine, sym, t, start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=3))
        if bars.empty:
            typer.secho(f"{t}: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
            continue
        res = scan(bars, t, cfg, h4=h4)
        ends = window_end_index(res.bars["time_utc"], cfg.sessions.new_york)
        bo = res.breakouts[(res.breakouts["time_utc"] >= start) & (res.breakouts["time_utc"] <= end)]
        sig = breakout_candidates(bo, base).reset_index(drop=True)
        mins = TIMEFRAME_MINUTES[t]
        moves = measure(res.bars, sig["idx"].to_numpy(), np.where(sig["direction"] == "bullish", 1.0, -1.0), mins, ends)
        ridx, rdir = random_signals(res.bars, start, end, ends)
        rmoves = measure(res.bars, ridx, rdir, mins, ends)
        s_sum, r_sum = summarize(moves), summarize(rmoves)
        hurdle = cost_hurdle_atr(res.bars, sig["idx"].to_numpy(), infer_point(res.bars), cfg.costs.spread_usd,
                                 cfg.costs.slippage_usd)
        typer.secho(f"\n{t}: {len(sig):,} breakout signals (London/NY, body >= {base['break_body_atr']} ATR, "
                    f"within {base.get('max_entry_beyond_atr', 1.0)} ATR of the level) vs {len(ridx):,} random candles",
                    bold=True)
        typer.echo(f"  cost hurdle: a round trip costs about {hurdle:.2f} ATR; a tradeable edge must move more than that")
        table = pd.DataFrame({
            "after": [labels.get(h, h) for h in s_sum["horizon"]],
            "signals": s_sum["n"],
            "avg move ATR": s_sum["avg_move_atr"].map("{:+.3f}".format),
            "95% interval": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(s_sum["ci_low"], s_sum["ci_high"], strict=True)],
            "% in profit": s_sum["pct_positive"].map("{:.0%}".format),
            "MFE": s_sum["avg_mfe_atr"].map("{:.2f}".format),
            "MAE": s_sum["avg_mae_atr"].map("{:.2f}".format),
            "edge ratio": s_sum["edge_ratio"].map("{:.2f}".format),
            "random move": r_sum.set_index("horizon").reindex(s_sum["horizon"])["avg_move_atr"].map(
                "{:+.3f}".format).to_numpy(),
            "random edge": r_sum.set_index("horizon").reindex(s_sum["horizon"])["edge_ratio"].map(
                "{:.2f}".format).to_numpy(),
        })
        typer.echo(table.to_string(index=False))
        keys = [h for h in ("60", "240", "session_end") if f"move_{h}" in moves]
        for col, groups in breakdowns(sig, moves, keys).items():
            txt = []
            for _, g in groups.iterrows():
                parts = ", ".join(f"{labels.get(h, h)} {g[f'move_{h}']:+.2f}/{g[f'edge_{h}']:.2f}" for h in keys)
                txt.append(f"{g[col]} ({int(g['n'])}): {parts}")
            typer.echo(f"  by {GROUPS[col]} [move ATR / edge ratio]: " + " · ".join(txt))
        pct = excursion_percentiles(moves)
        typer.echo("  where moves end by session end, all signals (ATR): " + " · ".join(
            f"{p}: against {a:.2f} / for {f:.2f}" for p, a, f in zip(pct["percentile"], pct["mae_atr"], pct["mfe_atr"],
                                                                    strict=True)))
        pd.concat([sig, moves.drop(columns=["idx"])], axis=1).to_csv(out_dir / f"signals_{t}_{period}.csv", index=False)
        pd.concat([s_sum.assign(kind="signal"), r_sum.assign(kind="random")]).to_csv(
            out_dir / f"summary_{t}_{period}.csv", index=False)
        img = plot_signal_study(s_sum, r_sum, out_dir / f"study_{t}_{period}.png",
                                f"Strategy D breakouts · {t} · {period} {start:%b %Y} - {end:%b %Y}", hurdle)
        typer.echo(f"  saved per-signal CSV, summary and {img.name}")
    typer.echo("\nNo rules change here. Stops and targets get chosen from ALL signals' moves, never the winners alone.")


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
