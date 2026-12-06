"""Run a backtest end to end: load bars, detect setups, pick candidates, simulate, size, compare, store.

The holdout period (testing.holdout_period) stays closed unless the caller opens it on purpose:
it is the one untouched test of rules that are frozen, and looking at it while still choosing
rules would turn it into more build data.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from xau.backtest.account import SIZING_MODES, run_account
from xau.backtest.baseline import eligible_candles, percentile_of, random_baseline
from xau.backtest.breakout import BREAKOUT_TRADE_EXTRAS, simulate_breakouts
from xau.backtest.metrics import pass_check, r_metrics
from xau.backtest.simulate import Market, simulate_variant
from xau.data.ingest import load_bars
from xau.data.quality import infer_point
from xau.db.models import BacktestRun, Equity, Signal, Trade
from xau.db.session import session_scope
from xau.engine.scan import scan
from xau.engine.sessions import window_end_index
from xau.settings import StrategyConfig
from xau.strategy.candidates import breakout_candidates, candidates, rules_from_config


class HoldoutLocked(Exception):
    pass


@dataclass
class VariantResult:
    variant: str
    trades: pd.DataFrame
    metrics: dict
    accounts: dict[str, dict]
    sized: dict[str, pd.DataFrame]
    baseline: np.ndarray
    baseline_pct: float | None
    verdict: dict
    run_id: int | None = None


@dataclass
class BacktestResult:
    period: str
    start: pd.Timestamp
    end: pd.Timestamp
    months: int
    variants: list[VariantResult] = field(default_factory=list)


def period_bounds(cfg: StrategyConfig, period: str, open_holdout: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
    t = cfg.testing
    def _d(x: str) -> date:
        return date.today() if str(x) == "today" else date.fromisoformat(str(x))
    if period == "build":
        a, b = t["build_period"]
    elif period in ("holdout", "all"):
        if not open_holdout:
            raise HoldoutLocked("The holdout is locked until the rules are frozen. Re-run with --open-holdout "
                                "only when you are ready to spend it (decision log).")
        a, b = (t["holdout_period"] if period == "holdout" else (t["build_period"][0], t["holdout_period"][1]))
    else:
        raise ValueError("period must be build, holdout or all")
    start = pd.Timestamp(datetime.combine(_d(a), time.min, tzinfo=UTC))
    end = pd.Timestamp(datetime.combine(_d(b), time.max, tzinfo=UTC))
    return start, end


def _git_commit(repo: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def run_backtest(cfg: StrategyConfig, engine: Engine, variants: list[str], period: str = "build",
                 open_holdout: bool = False, baseline_runs: int | None = None, repo: Path | None = None,
                 store: bool = True) -> BacktestResult:
    start, end = period_bounds(cfg, period, open_holdout)
    months = len(pd.period_range(start.tz_convert(None), end.tz_convert(None), freq="M"))
    sym = cfg.instrument.symbol
    runs = cfg.testing.get("random_baseline_runs", 1000) if baseline_runs is None else baseline_runs
    result = BacktestResult(period, start, end, months)

    by_tf: dict[str, list[str]] = {}
    for v in variants:
        sc = cfg.strategies.get(v)
        if sc is None:
            raise ValueError(f"unknown variant {v}")
        by_tf.setdefault(sc["entry_tf"], []).append(v)

    h4 = load_bars(engine, sym, "H4", start=start - pd.Timedelta(days=60), end=end + pd.Timedelta(days=30))
    for tf, tf_variants in by_tf.items():
        bars = load_bars(engine, sym, tf, start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=30))
        if bars.empty:
            raise RuntimeError(f"No {tf} bars stored. Run `xau data pull`.")
        res = scan(bars, tf, cfg, h4=h4)
        m = Market.from_bars(res.bars, cfg, infer_point(res.bars))
        setups = res.setups[(res.setups["sweep_time_utc"] >= start) & (res.setups["sweep_time_utc"] <= end)]
        breakouts = res.breakouts[(res.breakouts["time_utc"] >= start) & (res.breakouts["time_utc"] <= end)]
        ny_end = window_end_index(res.bars["time_utc"], cfg.sessions.new_york)
        for v in tf_variants:
            sc = cfg.strategies[v]
            if sc.get("family") == "breakout":
                trades = simulate_breakouts(m, breakout_candidates(breakouts, sc), v, cfg, sc, ny_end)
                t_exit = ny_end
            else:
                trades = simulate_variant(m, candidates(setups, v, rules_from_config(sc)), v, cfg, sc)
                t_exit = None
            met = r_metrics(trades, months)
            taken = trades[trades["status"] == "taken"]
            dist = random_baseline(m, eligible_candles(res.bars, start, end, t_exit), len(taken),
                                   taken["risk_atr"].to_numpy(dtype=float), cfg.stops_targets.target_r,
                                   cfg.costs.slippage_usd, runs, time_exit_idx=t_exit)
            pct = percentile_of(met.get("expectancy_r"), dist)
            accounts, sized = {}, {}
            for mode in SIZING_MODES:
                sized[mode], accounts[mode] = run_account(trades, cfg, mode)
            verdict = pass_check(met, pct, cfg.testing["pass_criteria"], cfg.account.risk_percent)
            vr = VariantResult(v, trades, met, accounts, sized, dist, pct, verdict)
            if store:
                vr.run_id = _store(engine, cfg, vr, start, end, repo)
            result.variants.append(vr)
    return result


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _json_safe(v):
    """Plain JSON values: NaN -> None, numpy scalars -> Python, timestamps -> ISO text."""
    if v is None:
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and np.isnan(v):
        return None
    return v


def _store(engine: Engine, cfg: StrategyConfig, vr: VariantResult, start, end, repo: Path | None) -> int:
    snapshot = cfg.model_dump(mode="json")
    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    metrics = json.loads(json.dumps({
        "r": vr.metrics, "accounts": vr.accounts, "baseline_percentile": vr.baseline_pct,
        "baseline_mean_r": float(vr.baseline.mean()) if vr.baseline.size else None,
        "baseline_p95_r": float(np.percentile(vr.baseline, 95)) if vr.baseline.size else None,
        "verdict": vr.verdict,
    }, default=str))
    mode = cfg.account.sizing_mode
    sized = vr.sized[mode].set_index("decision_idx") if not vr.sized[mode].empty else pd.DataFrame()
    with session_scope(engine) as s:
        run = BacktestRun(variant=vr.variant, is_baseline=False, config_snapshot=snapshot, config_hash=digest,
                          git_commit=_git_commit(repo) if repo else None, period_start=start.to_pydatetime(),
                          period_end=end.to_pydatetime(), metrics=metrics)
        s.add(run)
        s.flush()
        for t in vr.trades[vr.trades["status"].isin(["taken", "cancelled"])].itertuples(index=False):
            features = {k: _json_safe(getattr(t, k)) for k in ("sweep_kind", "h4_location", "h4_bias", "risk_atr")}
            features.update({c: _json_safe(getattr(t, c)) for c in BREAKOUT_TRADE_EXTRAS if hasattr(t, c)})
            sig = Signal(run_id=run.run_id, source="backtest", variant=vr.variant,
                         time_utc=pd.Timestamp(t.decision_time).to_pydatetime(), direction=t.direction,
                         swept_level=_num(t.sweep_level), sweep_extreme=_num(t.sweep_extreme),
                         mss_level=_num(t.mss_level), fvg_low=_num(t.fvg_low), fvg_high=_num(t.fvg_high),
                         entry=_num(t.entry), stop=_num(t.stop), target=_num(t.target), features=features)
            s.add(sig)
            s.flush()
            sz = sized.loc[t.decision_idx] if t.status == "taken" and t.decision_idx in sized.index else None
            s.add(Trade(
                signal_id=sig.signal_id,
                entry_time=pd.Timestamp(t.entry_time).to_pydatetime() if t.status == "taken" else None,
                entry_price=_num(t.entry) if t.status == "taken" else None,
                exit_time=pd.Timestamp(t.exit_time).to_pydatetime() if t.status == "taken" else None,
                exit_price=_num(t.exit), exit_reason=t.exit_reason if t.status == "taken" else "cancelled",
                lots=_num(sz["lots"]) if sz is not None else None,
                risk_usd=_num(sz["risk_usd"]) if sz is not None else None,
                pnl_usd=_num(sz["pnl_usd"]) if sz is not None else None,
                outcome_r=_num(t.outcome_r), mae_r=_num(t.mae_r), mfe_r=_num(t.mfe_r),
                sizing_note=(sz["note"] if sz is not None else t.reason),
            ))
        if not sized.empty:
            eq = sized[sized["lots"] > 0][["exit_time", "balance"]].drop_duplicates("exit_time", keep="last")
            peak = eq["balance"].cummax()
            for t_, bal, pk in zip(eq["exit_time"], eq["balance"], peak, strict=True):
                s.add(Equity(run_id=run.run_id, time_utc=pd.Timestamp(t_).to_pydatetime(), balance=float(bal),
                             drawdown_pct=float((pk - bal) / pk * 100) if pk else 0.0))
        return run.run_id
