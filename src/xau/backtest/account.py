"""Dollar results on a real account size, for each sizing mode (Master Spec: account and risk settings).

* strict  : lots = risk $ / (risk per oz x 100 oz), rounded down to the lot step; a trade the minimum
            lot cannot size within the risk limit is skipped (shows what a small standard account can take)
* min_lot : like strict, but never below the minimum lot; the real (larger) risk is recorded
* micro   : a 1 oz contract (micro / cent-style account), rounded down; skipped below the minimum lot

Risk per trade is a percent of the current balance (compounding) or a fixed dollar amount. The
account stops trading if it is wiped out. The drawdown circuit breaker is reported (date it would
trip), not enforced, so the R results stay comparable across modes.
"""

from __future__ import annotations

import math

import pandas as pd

from xau.settings import StrategyConfig

SIZING_MODES = ("strict", "min_lot", "micro")


def _round_down(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def run_account(trades: pd.DataFrame, cfg: StrategyConfig, mode: str) -> tuple[pd.DataFrame, dict]:
    """Size every taken trade in exit order. Returns (per-trade dollars, summary)."""
    acc, ins = cfg.account, cfg.instrument
    contract = 1.0 if mode == "micro" else ins.contract_size_oz
    taken = trades[trades["status"] == "taken"].sort_values("exit_idx", kind="stable")
    balance = peak = acc.starting_balance
    max_dd, breaker_time = 0.0, None
    out = []
    for t in taken.itertuples(index=False):
        if balance <= 0:
            out.append({"lots": 0.0, "risk_usd": 0.0, "pnl_usd": 0.0, "balance": balance, "note": "account wiped out"})
            continue
        want = balance * acc.risk_percent / 100 if acc.risk_mode == "percent" else acc.risk_fixed_usd
        per_lot = t.risk * contract
        lots = _round_down(want / per_lot, ins.lot_step)
        note = None
        if lots < ins.min_lot:
            if mode == "min_lot":
                lots, note = ins.min_lot, "min lot: risk above target"
            else:
                out.append({"lots": 0.0, "risk_usd": 0.0, "pnl_usd": 0.0, "balance": balance,
                            "note": "skipped: min lot too big for the risk"})
                continue
        risk_usd = lots * per_lot
        pnl = t.outcome_r * risk_usd
        balance = max(balance + pnl, 0.0)
        peak = max(peak, balance)
        dd = (peak - balance) / peak * 100 if peak > 0 else 0.0
        if dd >= cfg.risk_limits.max_drawdown_pct and breaker_time is None:
            breaker_time = t.exit_time
        max_dd = max(max_dd, dd)
        out.append({"lots": lots, "risk_usd": risk_usd, "pnl_usd": pnl, "balance": balance, "note": note})
    sized = pd.concat([taken.reset_index(drop=True), pd.DataFrame(out)], axis=1) if out else taken.assign(
        lots=[], risk_usd=[], pnl_usd=[], balance=[], note=[])
    traded = sized[sized["lots"] > 0] if not sized.empty else sized
    summary = {
        "mode": mode,
        "start_balance": acc.starting_balance,
        "end_balance": round(float(balance), 2),
        "return_pct": round((balance / acc.starting_balance - 1) * 100, 1),
        "max_drawdown_pct": round(max_dd, 1),
        "trades_sized": int(len(traded)),
        "trades_skipped": int(len(sized) - len(traded)),
        "avg_risk_pct": round(float((traded["risk_usd"] / (traded["balance"] - traded["pnl_usd"])).mean() * 100), 2)
        if len(traded) else None,
        "breaker_tripped": str(breaker_time) if breaker_time is not None else None,
    }
    return sized, summary
