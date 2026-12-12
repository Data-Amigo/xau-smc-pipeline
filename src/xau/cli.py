"""The `xau` command line. Run `xau --help` to see everything."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import typer
from sqlalchemy import desc, func, select

from xau.report import reported
from xau.settings import get_config, get_env

app = typer.Typer(help="Project XAU: data, backtest and forward-test pipeline for XAUUSD.", no_args_is_help=True)
config_app = typer.Typer(help="Strategy config.", no_args_is_help=True)
db_app = typer.Typer(help="Database.", no_args_is_help=True)
data_app = typer.Typer(help="Price data from MT5.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(db_app, name="db")
app.add_typer(data_app, name="data")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _root() -> Path:
    return REPO_ROOT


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
@reported("backtest", _root)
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
@reported("study", _root, name_param="signal")
def study_cmd(
    tf: str = typer.Option("M15,H1", help="Comma-separated timeframes to study (Strategy D only)."),
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Only once rules are frozen."),
    signal: str = typer.Option("d", help="d (D breakouts) | asian | trend (Donchian) | late (G1) | g2 (H4 filter)"),
    swap_long_points: float = typer.Option(
        None, "--swap-long-points", help="G2 only: swap long per night as MT5 shows it (points; negative = you pay)."),
) -> None:
    """Signal study: no stops, no targets, no costs. How far price moves in the signal direction at
    fixed horizons, the edge ratio (MFE / MAE), and the same for random candles. Saves per-signal
    data, a summary and a chart to data_out/study/. --signal picks the idea under test."""
    import pandas as pd

    if signal.lower() == "late":
        _study_late(period, open_holdout)
        return
    if signal.lower() == "g2":
        _study_g2(period, open_holdout, swap_long_points)
        return
    if signal.lower() in ("asian", "session", "trend"):
        _study_other(signal.lower(), period, open_holdout)
        return
    if signal.lower() != "d":
        typer.secho(f"unknown --signal {signal!r}: use d, asian or trend", fg=typer.colors.RED)
        raise typer.Exit(1)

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


def _study_g2(period: str, open_holdout: bool, swap_long_points: float | None) -> None:
    """G2: H4 trend filter, long only, vs buy-and-hold. Rules and pass rule: xau.research.trend_filter."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_equity_usd
    from xau.data.ingest import load_bars
    from xau.data.quality import infer_point
    from xau.db.session import get_engine
    from xau.engine.indicators import atr
    from xau.research import regimes as rg
    from xau.research import trend_filter as tf

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    h4 = load_bars(get_engine(), cfg.instrument.symbol, "H4", start=start - pd.Timedelta(days=150), end=end)
    if h4.empty:
        typer.secho("H4: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    h4 = h4.reset_index(drop=True)
    h4["atr"] = atr(h4, cfg.definitions.atr_period)
    lab = rg.label(h4, "H4")
    b = lab[(lab["time_utc"] >= start) & (lab["time_utc"] <= end)].reset_index(drop=True)
    point = infer_point(h4)
    costs = tf.Costs(point=point, slippage_usd=cfg.costs.slippage_usd, swap_long_points=swap_long_points or 0.0)
    g2 = tf.g2_trades(b, costs)
    bh = tf.buy_and_hold(b, costs)
    eq_g2, eq_bh = tf.equity_curve(b, g2, costs), tf.equity_curve(b, bh, costs)
    s_g2, s_bh = tf.summary(g2, eq_g2, b), tf.summary(bh, eq_bh, b)

    typer.secho(f"G2 H4 trend filter (long only) vs buy-and-hold · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · "
                "per 1 oz, after spread, slippage and swap", bold=True)
    if swap_long_points is None:
        typer.secho("  swap NOT set: results below assume no swap. Re-run with --swap-long-points <MT5 Swap long>.",
                    fg=typer.colors.YELLOW)
    else:
        typer.echo(f"  swap long {swap_long_points:+g} points per night = {costs.swap_usd_per_night:+.3f} USD per oz "
                   "(Wednesday x3)")
    rows = []
    for name, s_ in (("G2 trend filter", s_g2), ("buy and hold", s_bh)):
        rows.append({"approach": name, "trades": s_["trades"], "per month": f"{s_['trades_per_month']:.1f}",
                     "time in market": f"{s_['time_in_market']:.0%}", "total net USD": f"{s_['total_net_usd']:+,.0f}",
                     "max drawdown USD": f"{s_['max_drawdown_usd']:,.0f}",
                     "profit / drawdown": f"{s_['profit_to_drawdown']:.2f}",
                     "costs USD": f"{s_['cost_total_usd']:,.1f}", "swap USD": f"{s_['swap_total_usd']:+,.1f}"})
    typer.echo(pd.DataFrame(rows).to_string(index=False))
    yr = pd.DataFrame({"G2 trend filter": s_g2["years"], "buy and hold": s_bh["years"]}).rename_axis("year")
    typer.echo("  profit per calendar year (USD per oz, marked to market; 2021 = Sep-Dec):")
    typer.echo("  " + yr.to_string(float_format="{:+,.0f}".format).replace("\n", "\n  "))
    typer.echo(f"  G2 trades: win rate {s_g2['win_rate']:.0%} · average {s_g2['avg_net_usd']:+.2f} USD "
               f"({s_g2['ci_low']:+.2f} to {s_g2['ci_high']:+.2f}) · average hold {s_g2['avg_hold_days']:.1f} days")
    if len(g2):
        best, worst = g2["net_usd"].max(), g2["net_usd"].min()
        top3 = g2["net_usd"].nlargest(3).sum()
        typer.echo(f"  best trade {best:+.0f} · worst {worst:+.0f} · the 3 best trades make {top3:+,.0f} of the "
                   f"{g2['net_usd'].sum():+,.0f} total")
    years_ok = s_g2["years_positive"] >= 3
    ratio_ok = s_g2["profit_to_drawdown"] > s_bh["profit_to_drawdown"]
    passed = years_ok and ratio_ok
    typer.secho(f"  verdict: {'PASSES' if passed else 'FAILS'} the pre-agreed rule · profitable years "
                f"{s_g2['years_positive']} of {len(s_g2['years'])} (need 3) · profit/drawdown "
                f"{s_g2['profit_to_drawdown']:.2f} vs buy-and-hold {s_bh['profit_to_drawdown']:.2f}",
                fg=typer.colors.GREEN if passed else typer.colors.RED, bold=True)
    if swap_long_points is None:
        typer.echo("  (verdict without swap; a swap-charged account can only make G2 and buy-and-hold worse)")
    out = REPO_ROOT / "data_out" / "study"
    out.mkdir(parents=True, exist_ok=True)
    g2.to_csv(out / f"trades_G2_{period}.csv", index=False)
    pd.DataFrame({"g2": eq_g2, "buy_and_hold": eq_bh}).to_csv(out / f"equity_G2_{period}.csv")
    plot_equity_usd({"G2 trend filter": eq_g2, "Buy and hold": eq_bh}, out / f"equity_G2_{period}.png",
                    f"G2 H4 trend filter vs buy-and-hold · per 1 oz after costs · {period} {start:%b %Y} - "
                    f"{end:%b %Y}", in_market=g2)
    typer.echo(f"  saved trades, equity and equity_G2_{period}.png to data_out/study/")


def _study_late(period: str, open_holdout: bool) -> None:
    """G1 late-evening drift: buy at the reopen after the daily break, sell before 03:00 EAT, with
    real spreads. Rule and pass rule are in xau.research.late_drift (fixed before the run)."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.data.ingest import load_bars
    from xau.data.quality import infer_point
    from xau.db.session import get_engine
    from xau.research.late_drift import late_trades, summarize_trades
    from xau.research.signals import daily_bars

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    m15 = load_bars(get_engine(), cfg.instrument.symbol, "M15", start=start - pd.Timedelta(days=40), end=end)
    if m15.empty:
        typer.secho("M15: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    m15 = m15.reset_index(drop=True)
    d = daily_bars(m15, cfg.definitions.atr_period)
    datr = pd.Series(d["atr"].shift(1).to_numpy(), index=d["time_utc"])
    point = infer_point(m15)
    slip = cfg.costs.slippage_usd

    def in_period(t: pd.DataFrame) -> pd.DataFrame:
        return t[(t["trading_day"] >= start.floor("D")) & (t["trading_day"] <= end)].dropna(subset=["datr"])

    t = in_period(late_trades(m15, datr, point, slip))
    typer.secho(f"G1 late-evening drift · M15 · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · buy at the reopen after "
                "the daily break, sell before 03:00 EAT · real spreads, no swap (held between rollovers)", bold=True)
    if t.empty:
        typer.echo("No late sessions found.")
        return
    raw = m15["spread_points"].to_numpy(dtype=float) * point if "spread_points" in m15 else None
    s = summarize_trades(t)
    eat = t["entry_time"].dt.tz_convert("Africa/Nairobi").dt.strftime("%H:%M").value_counts()
    typer.echo(f"  {s['n']} trades · entry at {', '.join(eat.index[:2])} EAT · median hold {s['hold_minutes']:.0f} min · "
               f"spread recorded on {t['spread_recorded'].mean():.0%} of entry candles")
    if raw is not None and (raw > 0).any():
        typer.echo(f"  spread at entry: median ${s['median_spread_usd']:.2f} vs ${np.median(raw[raw > 0]):.2f} on a "
                   "typical candle")
    typer.echo(f"  per trade, 1 oz:  gross {s['gross_usd']:+.3f} USD ({s['pct_gross_positive']:.0%} up)  ·  "
               f"cost {s['cost_usd']:.3f} USD (spread + 2 x ${slip:.2f} slippage)  ·  net {s['net_usd']:+.3f} USD")
    typer.echo(f"  net 95% interval {s['ci_low']:+.3f} to {s['ci_high']:+.3f} USD · net positive "
               f"{s['pct_net_positive']:.0%} of trades · total net {s['total_net_usd_per_oz']:+.2f} USD per oz "
               "over the period")
    typer.echo(f"  in daily ATR: gross {s['gross_atr']:+.4f} · net {s['net_atr']:+.4f}")
    by = t.groupby("year").agg(trades=("net_usd", "size"), gross_usd=("gross_usd", "mean"), cost_usd=("cost_usd", "mean"),
                               net_usd=("net_usd", "mean"), net_positive=("net_usd", lambda x: (x > 0).mean()))
    typer.echo("  by year:")
    typer.echo("  " + by.to_string(formatters={"gross_usd": "{:+.3f}".format, "cost_usd": "{:.3f}".format,
                                               "net_usd": "{:+.3f}".format,
                                               "net_positive": "{:.0%}".format}).replace("\n", "\n  "))
    passed = s["ci_low"] > 0
    typer.secho(f"  verdict: {'PASSES' if passed else 'FAILS'} the pre-agreed rule (net average above 0 with its 95% "
                "interval above 0)", fg=typer.colors.GREEN if passed else typer.colors.RED, bold=True)
    t2 = in_period(late_trades(m15, datr, point, slip, entry_delay_bars=1))
    if not t2.empty:
        s2 = summarize_trades(t2)
        typer.echo(f"  learning only — entering 15 min after the reopen: spread ${s2['median_spread_usd']:.2f}, "
                   f"gross {s2['gross_usd']:+.3f}, net {s2['net_usd']:+.3f} USD "
                   f"({s2['ci_low']:+.3f} to {s2['ci_high']:+.3f})")
    out = REPO_ROOT / "data_out" / "study"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"trades_G1_{period}.csv", index=False)
    typer.echo(f"  saved per-trade data to data_out/study/trades_G1_{period}.csv")


def _study_other(kind: str, period: str, open_holdout: bool) -> None:
    """Session-drift (E1 / E2) or trend-persistence (F20D / F55D / F20H4) screening study.
    Definitions are in xau.research.signals and were fixed before the first run."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_signal_study
    from xau.data.ingest import load_bars
    from xau.data.quality import infer_point
    from xau.db.session import get_engine
    from xau.engine.indicators import atr
    from xau.engine.sessions import trading_day
    from xau.research import signals as sg
    from xau.research.signal_study import (
        TIME_GROUPS,
        add_time_groups,
        breakdowns,
        cost_hurdle_atr,
        measure_bars,
        random_bars,
        summarize,
    )

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    engine = get_engine()
    sym = cfg.instrument.symbol
    point_cache: dict[int, float] = {}
    out_dir = REPO_ROOT / "data_out" / "study"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_end = end                                 # nothing past the period: later prices stay unseen

    def load(tf: str, warmup_days: int) -> pd.DataFrame:
        b = load_bars(engine, sym, tf, start=start - pd.Timedelta(days=warmup_days), end=data_end)
        if b.empty:
            typer.secho(f"{tf}: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
            return b
        b = b.reset_index(drop=True)
        b["atr"] = atr(b, cfg.definitions.atr_period)
        return b

    def in_period(bars: pd.DataFrame, idx: np.ndarray, d: np.ndarray):
        t = bars["time_utc"].iloc[idx]
        keep = ((t >= start) & (t <= end) & bars["atr"].iloc[idx].notna()).to_numpy()
        return idx[keep], d[keep]

    def report(name: str, desc: str, bars: pd.DataFrame, idx: np.ndarray, d: np.ndarray, hz: dict[str, int],
               labels: dict[str, str], end_idx: np.ndarray | None, end_label: str, bench_dirs: list[float | None],
               fixed_len: int | None, groups: dict[str, str], group_shift_min: int = 0) -> None:
        moves = measure_bars(bars, idx, d, hz, end_idx, end_label)
        benches = []
        for bd in bench_dirs:
            ridx, rdir = random_bars(bars, start, end, size=20_000, seed=7, direction=bd)
            r_end = None
            if end_idx is not None and fixed_len:
                r_end = np.full(len(bars), len(bars))
                r_end[ridx] = np.minimum(ridx + fixed_len + 1, len(bars))
            benches.append(summarize(measure_bars(bars, ridx, rdir, hz, r_end, end_label)).set_index("horizon"))
        s_sum = summarize(moves)
        if id(bars) not in point_cache:
            point_cache[id(bars)] = infer_point(bars)
        hurdle = cost_hurdle_atr(bars, idx, point_cache[id(bars)], cfg.costs.spread_usd, cfg.costs.slippage_usd)
        bench_names = ["random " + ("either side" if bd is None else ("long" if bd > 0 else "short"))
                       for bd in bench_dirs]
        typer.secho(f"\n{name}: {desc} · {len(idx):,} signals", bold=True)
        typer.echo(f"  cost hurdle: a round trip costs about {hurdle:.3f} ATR (spread + slippage; swap not included)")
        table = pd.DataFrame({
            "after": [labels.get(h, h) for h in s_sum["horizon"]],
            "signals": s_sum["n"],
            "avg move ATR": s_sum["avg_move_atr"].map("{:+.3f}".format),
            "95% interval": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(s_sum["ci_low"], s_sum["ci_high"], strict=True)],
            "% in profit": s_sum["pct_positive"].map("{:.0%}".format),
            "edge ratio": s_sum["edge_ratio"].map("{:.2f}".format),
        })
        for bn, b in zip(bench_names, benches, strict=True):
            table[f"{bn} move"] = b.reindex(s_sum["horizon"])["avg_move_atr"].map("{:+.3f}".format).to_numpy()
            table[f"{bn} edge"] = b.reindex(s_sum["horizon"])["edge_ratio"].map("{:.2f}".format).to_numpy()
        typer.echo(table.to_string(index=False))
        # group by the trading day the trade belongs to: for a session signal that is the day the window
        # opens (the signal candle closes at the open, often on the previous calendar day)
        when = bars["time_utc"].iloc[idx] + pd.Timedelta(minutes=group_shift_min)
        sig = add_time_groups(pd.DataFrame({"time_utc": trading_day(when.reset_index(drop=True)).to_numpy(),
                                            "direction": np.where(d > 0, "long", "short")}))
        keys = [h for h in labels if f"move_{h}" in moves]
        keys = keys[-2:] if len(keys) > 2 else keys
        for col, g in breakdowns(sig, moves, keys, groups).items():
            if col == "direction" and g["direction"].nunique() < 2:
                continue
            txt = [f"{r[col]} ({int(r['n'])}): " + ", ".join(
                f"{labels.get(h, h)} {r[f'move_{h}']:+.2f}/{r[f'edge_{h}']:.2f}" for h in keys)
                for _, r in g.iterrows()]
            typer.echo(f"  by {groups[col]} [move ATR / edge ratio]: " + " · ".join(txt))
        tag = name.split()[0]
        pd.concat([sig, moves.drop(columns=["idx"])], axis=1).to_csv(out_dir / f"signals_{tag}_{period}.csv",
                                                                    index=False)
        pd.concat([s_sum.assign(kind="signal")] + [b.reset_index().assign(kind=bn)
                                                    for bn, b in zip(bench_names, benches, strict=True)]).to_csv(
            out_dir / f"summary_{tag}_{period}.csv", index=False)
        img = plot_signal_study(s_sum, benches[0].reset_index(), out_dir / f"study_{tag}_{period}.png",
                                f"{name} · {period} {start:%b %Y} - {end:%b %Y}", hurdle, labels=labels,
                                signal_name=tag + " signals", random_name=bench_names[0].capitalize())
        typer.echo(f"  saved per-signal CSV, summary and {img.name}")

    head = "session drift (E1, E2)" if kind != "trend" else "trend persistence (F20D, F55D, F20H4)"
    typer.secho(f"Signal study · {head} · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · no stops, targets or costs",
                bold=True)
    if kind in ("asian", "session"):
        h1 = load("H1", 7)
        if h1.empty:
            return
        idx, d, ends = sg.asian_long(h1, cfg.sessions.asian_range)
        idx, d = in_period(h1, idx, d)
        e1_len = int(np.median(ends[idx] - idx - 1)) if len(idx) else 6
        report("E1 Asian long", "long 00:00 -> 06:00 UTC", h1, idx, d, {"1": 1, "3": 3}, {"1": "1h", "3": "3h",
               "window_end": "window end"}, ends, "window_end", [1.0, None], e1_len, TIME_GROUPS, 60)
        idx, d, ends = sg.west_short(h1, cfg.sessions.london)
        idx, d = in_period(h1, idx, d)
        e2_len = int(np.median(ends[idx] - idx - 1)) if len(idx) else 15
        report("E2 West short", "short 07:00 London -> 17:00 New York", h1, idx, d, {"1": 1, "3": 3, "6": 6},
               {"1": "1h", "3": "3h", "6": "6h", "window_end": "window end"}, ends, "window_end", [-1.0, None],
               e2_len, TIME_GROUPS, 60)
    else:
        h1 = load("H1", 120)
        if not h1.empty:
            daily = sg.daily_bars(h1, cfg.definitions.atr_period)
            dl = {"1": "1d", "5": "5d", "10": "10d", "20": "20d"}
            for n in (20, 55):
                idx, d = in_period(daily, *sg.donchian_signals(daily, n))
                report(f"F{n}D daily Donchian {n}", f"first daily close beyond the {n}-day channel", daily, idx, d,
                       {k: int(k) for k in dl}, dl, None, "", [None, 1.0], None,
                       {"direction": "direction", "year": "year"})
        h4 = load("H4", 60)
        if not h4.empty:
            hl = {"1": "4h", "3": "12h", "6": "1d", "12": "2d", "30": "5d"}
            idx, d = in_period(h4, *sg.donchian_signals(h4, 20))
            report("F20H4 H4 Donchian 20", "first H4 close beyond the 20-candle channel", h4, idx, d,
                   {k: int(k) for k in hl}, hl, None, "", [None, 1.0], None,
                   {"direction": "direction", "year": "year"})
    typer.echo("\nReading rule (agreed before the run): real = edge ratio clearly above random AND the 95% interval"
               " above 0 at some horizon; payable = average move above the cost hurdle. Breakdowns are for learning.")


@app.command("review")
def review_cmd(
    variant: str = typer.Option("A1", help="Backtest variant whose trades to chart."),
    period: str = typer.Option("build", help="Which saved backtest (build | holdout | all)."),
    n: int = typer.Option(6, help="Charts per group: wins, near misses, quick losses."),
) -> None:
    """Chart backtest trades for a visual review: wins, near misses (+1R or more, then stopped) and
    quick losses, plus how far losing trades went in favour first. Reads
    data_out/backtest/trades_<variant>_<period>.csv (run `xau backtest` first)."""
    import pandas as pd

    from xau.charts import TRADE_GROUPS, pick_trades, plot_trade, trade_group
    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.strategy.candidates import VARIANT_TIMEFRAME

    v = variant.upper()
    src = REPO_ROOT / "data_out" / "backtest" / f"trades_{v}_{period}.csv"
    if not src.exists():
        typer.secho(f"{src.name} not found. Run `xau backtest --variants {v}` first.", fg=typer.colors.RED)
        raise typer.Exit(1)
    trades = pd.read_csv(src)
    for c in ("entry_time", "exit_time", "sweep_time_utc", "decision_time"):
        if c in trades:
            trades[c] = pd.to_datetime(trades[c], utc=True)
    taken = trades[trades["status"] == "taken"]
    if taken.empty:
        typer.echo("No taken trades in that file.")
        return
    tf = VARIANT_TIMEFRAME.get(v, "M15")
    groups = taken.apply(trade_group, axis=1)
    losers = taken[taken["exit_reason"] == "stop"]
    typer.secho(f"{v} · {period} · {len(taken)} trades · win rate {(taken['outcome_r'] > 0).mean():.0%} · "
                f"average {taken['outcome_r'].mean():+.3f}R", bold=True)
    for g, label in TRADE_GROUPS.items():
        typer.echo(f"  {g:<10} {int((groups == g).sum()):>4}  {label}")
    if len(losers):
        typer.echo("  losing trades, how far they went in favour before the stop: "
                   + " · ".join(f"+{x}R or more {(losers['mfe_r'] >= x).mean():.0%}" for x in (0.5, 1.0, 1.5)))
    typer.echo(f"  stop size: median {taken['risk_atr'].median():.1f}×ATR (${taken['risk'].median():.2f}); "
               f"break-even win rate at 2R = 33%")
    picks = pick_trades(taken, n)
    engine = get_engine()
    sym = get_config().instrument.symbol
    out_dir = REPO_ROOT / "data_out" / "review" / v
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, tr in picks.iterrows():
        start = tr["sweep_time_utc"] - pd.Timedelta(hours=12)
        end = tr["exit_time"] + pd.Timedelta(hours=6)
        bars = load_bars(engine, sym, tf, start=start, end=end).reset_index(drop=True)
        if bars.empty:
            continue
        path = out_dir / f"{tr['group']}_{tr['entry_time']:%Y%m%d_%H%M}_{tr['direction']}.png"
        plot_trade(bars, tr, path, tf)
    typer.echo(f"  saved {len(picks)} charts to {out_dir.relative_to(REPO_ROOT)}")


@app.command("anatomy")
@reported("anatomy", _root)
def anatomy_cmd(
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Only once rules are frozen."),
) -> None:
    """Market anatomy, part 1 (the clock): how gold moves through the day on M15, in Nairobi time.
    Activity and direction per 30 minutes, each session's share of the day, where the day's high and
    low form, what London does with the Asian range, how New York follows London, and fixed clock
    events. Description only: patterns become hypotheses for `xau study`. Saves to data_out/anatomy/."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_anatomy_clock, plot_day_extremes
    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.research import anatomy as an
    from xau.research.signals import daily_bars

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    engine = get_engine()
    sym = cfg.instrument.symbol
    m15 = load_bars(engine, sym, "M15", start=start - pd.Timedelta(days=40), end=end)
    if m15.empty:
        typer.secho("M15: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    d = daily_bars(m15, cfg.definitions.atr_period)
    datr_prev = pd.Series(d["atr"].shift(1).to_numpy(), index=d["time_utc"])
    b = an.prepare(m15, datr_prev)
    b = b[(b["trading_day"] >= start.floor("D")) & (b["trading_day"] <= end)].reset_index(drop=True)
    out = REPO_ROOT / "data_out" / "anatomy"
    out.mkdir(parents=True, exist_ok=True)
    pct = "{:.0%}".format
    num = "{:+.3f}".format

    def show(df: pd.DataFrame, fmt: dict) -> None:
        df = df.copy()
        for col, f in fmt.items():
            if col in df:
                df[col] = df[col].map(f)
        typer.echo(df.to_string(index=False))

    days = b["trading_day"].nunique()
    typer.secho(f"Market anatomy · the clock · M15 · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · {days:,} trading "
                "days · times in Nairobi (EAT) · moves in daily ATR", bold=True)

    typer.secho("\n1. Sessions: share of the day's movement and average net move", bold=True)
    sess = an.session_table(b)
    sess["95% interval"] = [f"{a:+.3f} to {c:+.3f}" for a, c in zip(sess["ci_low"], sess["ci_high"], strict=True)]
    show(sess.drop(columns=["ci_low", "ci_high"]), {"share_of_travel": pct, "move_atr": num, "pct_up": pct})
    typer.echo("  asia = 03:00 EAT to London 07:00 · london = to New York 08:00 · new_york = to New York 17:00 · "
               "late = to 03:00 EAT")

    slots = an.slot_table(b)
    order = an.slot_order()
    allyr = slots[slots["season"] == "all year"].set_index("eat_slot").reindex(order)
    top = allyr.sort_values("range_atr", ascending=False).head(6)
    typer.secho("\n2. Busiest 30-minute slots (all year, EAT)", bold=True)
    typer.echo("  " + " · ".join(f"{k} {v:.3f}" for k, v in top["range_atr"].items())
               + f"   (quietest: {allyr['range_atr'].idxmin()} {allyr['range_atr'].min():.3f})")
    for season in ("UK winter", "UK summer"):
        s = slots[slots["season"] == season].set_index("eat_slot")["range_atr"]
        typer.echo(f"  {season}: busiest " + ", ".join(s.sort_values(ascending=False).head(3).index))
    sig = allyr[(allyr["ci_low"] > 0) | (allyr["ci_high"] < 0)]
    typer.secho("\n3. Slots whose average move excludes 0 (95%) — expect about 2 of 48 by chance", bold=True)
    if sig.empty:
        typer.echo("  none")
    for k, r in sig.iterrows():
        typer.echo(f"  {k}: {r['move_atr']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f}), up {r['pct_up']:.0%}, "
                   f"same sign in {int(r['years_up']) if r['move_atr'] > 0 else int(r['years'] - r['years_up'])}"
                   f" of {int(r['years'])} years")

    ext = an.day_extremes(b)
    typer.secho("\n4. Where the day's high and low are made", bold=True)
    tab = pd.DataFrame({"day's high": ext["high_session"].value_counts(normalize=True),
                        "day's low": ext["low_session"].value_counts(normalize=True)}).reindex(an.SESSION_ORDER)
    show(tab.reset_index(names="session"), {"day's high": pct, "day's low": pct})
    for col, label in (("high_eat_hour", "high"), ("low_eat_hour", "low")):
        vc = ext[col].value_counts(normalize=True).head(3)
        typer.echo(f"  most common hours for the day's {label}: " + ", ".join(f"{h:02d}:00 {v:.0%}" for h, v in vc.items()))

    tr = an.transitions(b, cfg.sessions.asian_range)
    ts = an.transition_summary(tr)
    typer.secho(f"\n5. Asia -> London ({len(tr):,} days; Asian range median {tr['asian_range_atr'].median():.2f} daily ATR)",
                bold=True)
    typer.echo("  London took the Asian: " + " · ".join(f"{k} {v:.0%}" for k, v in ts["london_took"]["share"].items()))
    afb = ts["after_first_break"]
    show(afb, {c: pct for c in afb.columns if c not in ("london_broke_first", "days")})
    typer.secho("\n6. London -> New York: does New York keep London's direction? (coin flip = 50%)", bold=True)
    ln = ts["london_to_ny"]
    ln["95% interval"] = [f"{a:+.3f} to {c:+.3f}" for a, c in zip(ln["ci_low"], ln["ci_high"], strict=True)]
    show(ln.drop(columns=["ci_low", "ci_high"]), {"ny_same_direction": pct, "ny_move_in_london_dir_atr": num})

    ev = an.clock_events(b)
    typer.secho("\n7. Fixed clock events (every weekday, news or not): 15-min candle vs the hour before, then the next hour",
                bold=True)
    ev["95% interval"] = [f"{a:+.3f} to {c:+.3f}" for a, c in zip(ev["ci_low"], ev["ci_high"], strict=True)]
    show(ev.drop(columns=["ci_low", "ci_high"]), {"event_range_atr": "{:.3f}".format,
                                                   "hour_before_range_atr": "{:.3f}".format,
                                                   "spike_x": "{:.2f}x".format, "next_hour_move_atr": num,
                                                   "pct_up": pct})

    slots.to_csv(out / f"slots_{period}.csv", index=False)
    sess.to_csv(out / f"sessions_{period}.csv", index=False)
    ext.to_csv(out / f"day_extremes_{period}.csv", index=False)
    tr.to_csv(out / f"transitions_{period}.csv", index=False)
    ev.to_csv(out / f"clock_events_{period}.csv", index=False)
    span = f"{period} {start:%b %Y} - {end:%b %Y}"
    plot_anatomy_clock(slots, order, out / f"clock_{period}.png", f"Gold through the day · M15 · {span}")
    plot_day_extremes(ext, out / f"day_extremes_{period}.png", f"Where the day's high and low are made · {span}")
    typer.echo(f"\nSaved tables and charts (clock_{period}.png, day_extremes_{period}.png) to data_out/anatomy/")
    typer.echo("Description only. A pattern counts when it has a reason (open, auction, news), holds in most years, "
               "and then passes a signal study defined in advance.")


@app.command("regimes")
@reported("regimes", _root)
def regimes_cmd(
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Only once rules are frozen."),
) -> None:
    """Market anatomy, part 2a: trends, ranges and structure shifts on D1, H4 and H1. Landscape,
    persistence by trend strength, alignment across timeframes, range behaviour and follow-through
    after structure shifts. Definitions are in xau.research.regimes (fixed before the first run)."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_persistence
    from xau.data.ingest import load_bars
    from xau.db.session import get_engine
    from xau.engine.indicators import atr
    from xau.research import regimes as rg
    from xau.research.signal_study import measure_bars, random_bars, summarize
    from xau.research.signals import daily_bars

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    engine = get_engine()
    sym = cfg.instrument.symbol
    h1 = load_bars(engine, sym, "H1", start=start - pd.Timedelta(days=250), end=end).reset_index(drop=True)
    h4 = load_bars(engine, sym, "H4", start=start - pd.Timedelta(days=150), end=end).reset_index(drop=True)
    if h1.empty or h4.empty:
        typer.secho("H1 / H4: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    period_ = cfg.definitions.atr_period
    h1["atr"], h4["atr"] = atr(h1, period_), atr(h4, period_)
    d1 = daily_bars(h1, period_)
    lab = {"D1": rg.label(d1, "D1"), "H4": rg.label(h4, "H4"), "H1": rg.label(h1, "H1")}
    inside = {k: v[(v["time_utc"] >= start) & (v["time_utc"] <= end) & v["atr"].notna()].reset_index(drop=True)
              for k, v in lab.items()}
    out = REPO_ROOT / "data_out" / "regimes"
    out.mkdir(parents=True, exist_ok=True)
    pct, num = "{:.0%}".format, "{:+.3f}".format

    def table(df: pd.DataFrame, extra: list[str] | None = None) -> None:
        d = df.copy()
        d["95% interval"] = [f"{a:+.3f} to {c:+.3f}" for a, c in zip(d["ci_low"], d["ci_high"], strict=True)]
        cols = (extra or []) + ["group", "n", "move_atr", "95% interval", "pct_positive"]
        d = d[cols]
        d["move_atr"], d["pct_positive"] = d["move_atr"].map(num), d["pct_positive"].map(pct)
        typer.echo(d.to_string(index=False))

    typer.secho(f"Market anatomy · part 2a · trends, ranges, structure shifts · {period} {start:%Y-%m-%d} -> "
                f"{end:%Y-%m-%d} · moves in ATR of each timeframe, in the direction tested", bold=True)

    typer.secho("\n1. Landscape", bold=True)
    land = pd.DataFrame([rg.landscape(inside[k], k) for k in ("D1", "H4", "H1")])
    show = land.copy()
    for c in ("structure_up", "structure_down", "weak", "moderate", "strong"):
        show[c] = show[c].map(pct)
    show["median_trend_days"] = show["median_trend_days"].map("{:.1f}".format)
    show["flips_per_month"] = show["flips_per_month"].map("{:.1f}".format)
    typer.echo(show.to_string(index=False))
    typer.echo("  strength buckets on |S| (t-stat of the last 20 returns): weak < 1, moderate 1-2, strong >= 2")

    typer.secho("\n2. Persistence: next move in the trend's direction (vs plain long / short)", bold=True)
    pers = {}
    for k in ("D1", "H4", "H1"):
        pers[k] = rg.persistence(inside[k], k)
        typer.secho(f"  {k}", bold=True)
        table(pers[k], ["horizon"])
    main_hz = {"D1": "5d", "H4": "1d", "H1": "4h"}
    typer.secho("  by year (average move in the trend's direction, all directions together):", bold=True)
    for k in ("D1", "H4"):
        by = rg.persistence_by_year(inside[k], k, main_hz[k])
        typer.echo(f"  {k} {main_hz[k]}:\n  " + by.to_string(float_format="{:+.3f}".format).replace("\n", "\n  "))

    typer.secho("\n3. Alignment at each H4 close: D1 + H4 + H1 structure", bold=True)
    al = rg.alignment(inside["H4"], lab["D1"], lab["H1"])
    typer.echo("  share of H4 closes: " + " · ".join(f"{k} {v:.0%}" for k, v in al.attrs["share"].items()))
    table(al, ["horizon"])

    typer.secho("\n4. Ranges: does the next candle continue (+) or reverse (-) the last one?", bold=True)
    for k in ("D1", "H4"):
        rb = rg.range_behaviour(inside[k], k)
        typer.secho(f"  {k} (efficiency-ratio thirds cut at {rb.attrs['cuts'][0]:.2f} / {rb.attrs['cuts'][1]:.2f})",
                    bold=True)
        table(rb)

    typer.secho("\n5. Structure shifts: move in the new direction after a flip (vs random entries)", bold=True)
    for k in ("D1", "H4"):
        b = lab[k]
        idx = np.flatnonzero(b["flip"].to_numpy() & (b["time_utc"] >= start).to_numpy()
                             & (b["time_utc"] <= end).to_numpy())
        d = np.where(b["structure"].to_numpy()[idx] == "up", 1.0, -1.0)
        hz = rg.HORIZONS[k]
        s = summarize(measure_bars(b, idx, d, hz))
        rnd = {}
        for nm, bd in (("random either side", None), ("random long", 1.0)):
            ri, rd = random_bars(b, start, end, size=20_000, seed=7, direction=bd)
            rnd[nm] = summarize(measure_bars(b, ri, rd, hz)).set_index("horizon")
        typer.secho(f"  {k}: {len(idx)} flips ({int((d > 0).sum())} to up, {int((d < 0).sum())} to down)", bold=True)
        t = pd.DataFrame({"after": s["horizon"], "flips": s["n"], "move_atr": s["avg_move_atr"].map(num),
                          "95% interval": [f"{a:+.3f} to {c:+.3f}" for a, c in zip(s["ci_low"], s["ci_high"],
                                                                                 strict=True)],
                          "edge_ratio": s["edge_ratio"].map("{:.2f}".format)})
        for nm, r in rnd.items():
            t[f"{nm} move"] = r.reindex(s["horizon"])["avg_move_atr"].map(num).to_numpy()
            t[f"{nm} edge"] = r.reindex(s["horizon"])["edge_ratio"].map("{:.2f}".format).to_numpy()
        typer.echo(t.to_string(index=False))
        for side, sg_ in (("up", 1.0), ("down", -1.0)):
            m = d == sg_
            if m.any():
                ss = summarize(measure_bars(b, idx[m], d[m], hz))
                typer.echo(f"    flips to {side}: " + " · ".join(f"{h} {v:+.3f}" for h, v in
                                                               zip(ss["horizon"], ss["avg_move_atr"], strict=True)))

    land.to_csv(out / f"landscape_{period}.csv", index=False)
    pd.concat([v.assign(tf=k) for k, v in pers.items()]).to_csv(out / f"persistence_{period}.csv", index=False)
    al.to_csv(out / f"alignment_{period}.csv", index=False)
    span = f"{period} {start:%b %Y} - {end:%b %Y}"
    plot_persistence({"D1 · next 5 days": pers["D1"][pers["D1"]["horizon"] == "5d"],
                      "H4 · next day": pers["H4"][pers["H4"]["horizon"] == "1d"]},
                     out / f"persistence_{period}.png", f"Do trends continue? By trend strength · {span}")
    typer.echo(f"\nSaved tables and persistence_{period}.png to data_out/regimes/")
    typer.echo("Description only. A pattern counts when it has a reason, holds in most years, and then passes a "
               "test defined in advance.")


@app.command("turtle")
@reported("turtle", _root)
def turtle_cmd(
    period: str = typer.Option("build", help="build (default) | holdout | all"),
    open_holdout: bool = typer.Option(False, "--open-holdout", help="Only for the final, frozen version."),
    swap_long_points: float = typer.Option(None, "--swap-long-points", help="MT5 Swap long, points per night."),
    swap_short_points: float = typer.Option(None, "--swap-short-points", help="MT5 Swap short, points per night."),
    equity: float = typer.Option(10_000.0, help="Notional test account (USD)."),
    check: int = typer.Option(5, help="Random trades per system to chart for checking by hand in MT5."),
) -> None:
    """Strategy T: the Turtle system on gold, System 1 and System 2, exactly as the agreed rulebook
    (spec doc, section "Strategy T"). Reports section 9, the pass rule, and charts random trades
    for the hand check (section 11) before any result should be trusted."""
    import pandas as pd

    from xau.backtest.runner import HoldoutLocked, period_bounds
    from xau.charts import plot_equity_usd, plot_turtle_trade
    from xau.data.ingest import load_bars
    from xau.data.quality import infer_point
    from xau.db.session import get_engine
    from xau.research.signals import daily_bars
    from xau.strategy import turtle as tt

    cfg = get_config()
    try:
        start, end = period_bounds(cfg, period, open_holdout)
    except HoldoutLocked as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc
    h1 = load_bars(get_engine(), cfg.instrument.symbol, "H1", start=start - pd.Timedelta(days=150), end=end)
    if h1.empty:
        typer.secho("H1: no bars stored. Run `xau data pull`.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    h1 = h1.reset_index(drop=True)
    point = infer_point(h1)
    daily = daily_bars(h1)
    levels = tt.daily_levels(daily)
    ins = cfg.instrument
    out = REPO_ROOT / "data_out" / "turtle"
    out.mkdir(parents=True, exist_ok=True)

    in_p = daily[(daily["time_utc"] >= start.floor("D")) & (daily["time_utc"] <= end)]
    g0, g1 = float(in_p["open"].iloc[0]), float(in_p["close"].iloc[-1])
    typer.secho(f"Strategy T · Turtle on {ins.symbol} · {period} {start:%Y-%m-%d} -> {end:%Y-%m-%d} · "
                f"${equity:,.0f} notional · 1 lot = {ins.contract_size_oz:g} oz", bold=True)
    typer.echo(f"  gold over the period: {g0:,.2f} -> {g1:,.2f} ({g1 / g0 - 1:+.1%}) · "
               f"{len(in_p)} trading days")
    for name, val in (("Swap long", swap_long_points), ("Swap short", swap_short_points)):
        if val is None:
            typer.secho(f"  {name} NOT set: treated as 0 (pass --{name.lower().replace(' ', '-')}-points).",
                        fg=typer.colors.YELLOW)
    results, rows = {}, []
    for system in tt.SYSTEMS:
        p = tt.TurtleParams(system=system, start_equity=equity, contract_oz=ins.contract_size_oz,
                            lot_step=ins.lot_step, min_lot=ins.min_lot, point=point,
                            slippage_usd=cfg.costs.slippage_usd, swap_long_points=swap_long_points or 0.0,
                            swap_short_points=swap_short_points or 0.0)
        res = tt.run_turtle(h1, start, end, p, daily=daily)
        r = tt.report(res)
        results[system] = (res, r)
        if r["trades"] == 0:
            rows.append({"system": system, "trades": 0})
            continue
        rows.append({
            "system": system, "trades": r["trades"], "long/short": f"{r['longs']}/{r['shorts']}",
            "win rate": f"{r['win_rate']:.0%}", "avg win": f"{r['avg_win_usd']:,.0f}",
            "avg loss": f"{r['avg_loss_usd']:,.0f}", "win/loss": f"{r['payoff']:.2f}",
            "expectancy R": f"{r['expectancy_r']:+.2f}", "net USD": f"{r['total_net_usd']:+,.0f}",
            "return": f"{r['return_pct']:+.1%}", "max DD": f"{r['max_dd_pct']:.1%}",
            "losing streak": r["longest_losing_streak"], "avg Units": f"{r['avg_units']:.1f}",
            "avg hold d": f"{r['avg_hold_days']:.0f}"})
    typer.echo(pd.DataFrame(rows).to_string(index=False))
    for system, (res, r) in results.items():
        if r["trades"] == 0:
            continue
        typer.secho(f"\n  {system}", bold=True)
        top3 = res["trades"]["net_usd"].nlargest(3).sum()
        typer.echo(f"    long trades {r['long_net_usd']:+,.0f} USD · short trades {r['short_net_usd']:+,.0f} USD · "
                   f"the 3 best trades made {top3:+,.0f} of the {r['total_net_usd']:+,.0f} USD net")
        typer.echo(f"    costs: spread {r['spread_usd']:,.0f} · slippage {r['slippage_usd']:,.0f} · swap "
                   f"{r['swap_usd']:+,.0f} USD · signals not traded: {r['skipped']}")
        y = r["yearly"].rename_axis("year").rename("net USD")
        typer.echo("    by year: " + " · ".join(f"{k} {v:+,.0f}" for k, v in y.items()))
        checks = [
            ("net profit after all costs", r["total_net_usd"] > 0),
            ("win rate 30-45%", 0.30 <= r["win_rate"] <= 0.45),
            ("average win >= 2x average loss", (r["payoff"] or 0) >= 2.0),
            ("max drawdown <= 25%", r["max_dd_pct"] <= 0.25)]
        typer.echo("    pass rule: " + " · ".join(f"{'OK' if ok else 'NO'} {lbl}" for lbl, ok in checks))
        typer.secho(f"    verdict: {'PASSES' if r['passes'] else 'FAILS'} on {period} "
                    f"(the holdout run is a separate, single step)",
                    fg=typer.colors.GREEN if r["passes"] else typer.colors.RED, bold=True)
        res["trades"].to_csv(out / f"trades_{system}_{period}.csv", index=False)
        res["skipped"].to_csv(out / f"skipped_{system}_{period}.csv", index=False)
        if len(res["shadow"]):
            res["shadow"].to_csv(out / f"shadow_{system}_{period}.csv", index=False)
        t = res["trades"]
        picks = t.sample(min(check, len(t)), random_state=7).sort_values("entry_time")
        p = res["params"]
        for k, (_, tr) in enumerate(picks.iterrows(), start=1):
            plot_turtle_trade(daily, levels, tr, out / f"check_{system}_{period}_{k}.png", p.entry_days, p.exit_days)
        typer.echo(f"    hand check: {len(picks)} charts check_{system}_{period}_1..{len(picks)}.png "
                   "(compare entry level, stop, exit and size with MT5 before trusting any number)")
    curves = {f"{s} account": res["equity"] - equity for s, (res, r) in results.items() if r["trades"]}
    if curves:
        plot_equity_usd(curves, out / f"equity_{period}.png",
                        f"Turtle on gold · profit on a ${equity:,.0f} account after costs · {period}",
                        ylabel="Profit on the account (USD), marked to market, after costs")
    typer.echo(f"\nSaved trades, skipped signals, equity_{period}.png and the check charts to data_out/turtle/")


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
