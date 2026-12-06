"""Loads and validates the two settings sources.

* config/strategy_config.yaml - trading settings (in git)
* .env                        - secrets and machine details (never in git)

A bad value stops the program at start-up with a clear message, before any data is touched.
"""

from __future__ import annotations

from datetime import date, time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Timeframe = Literal["M1", "M5", "M15", "M30", "H1", "H4", "D1"]

TIMEFRAME_MINUTES: dict[str, int] = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Instrument(_Strict):
    symbol: str
    contract_size_oz: float = Field(gt=0)
    min_lot: float = Field(gt=0)
    lot_step: float = Field(gt=0)


class Account(_Strict):
    starting_balance: float = Field(gt=0)
    risk_mode: Literal["percent", "fixed"]
    risk_percent: float = Field(gt=0, le=100)
    risk_fixed_usd: float = Field(gt=0)
    sizing_mode: Literal["strict", "min_lot", "micro"]


class Costs(_Strict):
    spread_usd: float | Literal["from_data"]
    slippage_usd: float = Field(ge=0)


class RiskLimits(_Strict):
    max_open_trades: int = Field(ge=1)
    max_trades_per_day: int = Field(ge=1)
    daily_loss_limit_r: float = Field(gt=0)
    max_drawdown_pct: float = Field(gt=0, le=100)
    news_blackout_min: int = Field(ge=0)
    kill_switch_dd_multiple: float = Field(gt=0)


class DataConfig(_Strict):
    timeframes: list[Timeframe]
    history_start: date
    chunk: Literal["month"] = "month"
    overlap_bars: int = Field(default=3, ge=0)


class QualityConfig(_Strict):
    daily_break_max_minutes: int = Field(gt=0)
    critical_gap_hours: float = Field(gt=0)
    spike_range_multiple: float = Field(gt=1)
    spike_gap_multiple: float = Field(gt=1)
    spread_multiple: float = Field(gt=1)
    cross_tf_tolerance_points: float = Field(ge=0)
    cross_tf_max_mismatch_pct: float = Field(ge=0)
    completeness_min_ratio: float = Field(gt=0, le=1)
    expected_weekly_open_hours_utc: list[int]


class StopsTargets(_Strict):
    stop_buffer_atr: float = Field(ge=0)
    min_stop_atr: float = Field(gt=0)
    max_stop_atr: float = Field(gt=0)
    target_r: float = Field(gt=0)
    b_target_use_opposite_range_if_further: bool = True

    @model_validator(mode="after")
    def _stop_range(self) -> StopsTargets:
        if self.min_stop_atr >= self.max_stop_atr:
            raise ValueError("stops_targets.min_stop_atr must be below max_stop_atr")
        return self


class SessionWindow(_Strict):
    """A daily window in one market's local clock, e.g. London 07:00-10:00 Europe/London."""

    tz: str
    start: time
    end: time

    @field_validator("tz")
    @classmethod
    def _known_zone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown time zone {v!r} (on Windows: pip install tzdata)") from exc
        return v

    @model_validator(mode="after")
    def _start_before_end(self) -> SessionWindow:
        if self.start >= self.end:
            raise ValueError("session start must be before its end (windows may not cross midnight)")
        return self


class Sessions(_Strict):
    asian_range: SessionWindow
    london: SessionWindow
    new_york: SessionWindow


class Definitions(_Strict):
    atr_period: int = Field(ge=1)
    swing_n: dict[Timeframe, int]
    equal_level_tolerance_atr: float = Field(gt=0)
    sweep_min_atr: float = Field(ge=0)
    sweep_max_atr: float = Field(gt=0)
    mss_window_candles: int = Field(ge=1)
    displacement_body_atr: float = Field(gt=0)
    fvg_min_atr: float = Field(ge=0)
    premium_discount_split: float = Field(gt=0, lt=1)
    pool_lookback_bars: int = Field(ge=1)
    invalidation_buffer_atr: float = Field(default=0.0, ge=0)
    round_number_step: float = Field(default=10.0, gt=0)
    round_number_rearm_candles: int = Field(default=8, ge=1)

    @field_validator("swing_n")
    @classmethod
    def _positive_n(cls, v: dict[str, int]) -> dict[str, int]:
        if any(n < 1 for n in v.values()):
            raise ValueError("swing_n values must be at least 1")
        return v

    @model_validator(mode="after")
    def _sweep_band(self) -> Definitions:
        if self.sweep_min_atr >= self.sweep_max_atr:
            raise ValueError("sweep_min_atr must be below sweep_max_atr")
        return self


class Execution(_Strict):
    market_fill: Literal["next_bar_open"] = "next_bar_open"
    same_bar_stop_and_target: Literal["stop_first"] = "stop_first"


class StrategyConfig(BaseModel):
    """The whole strategy_config.yaml. Sections not yet used by code (strategies, testing) are kept
    as plain dicts until their milestone gives them a typed model."""

    model_config = ConfigDict(extra="forbid")

    instrument: Instrument
    account: Account
    costs: Costs
    risk_limits: RiskLimits
    data: DataConfig
    quality: QualityConfig
    sessions: Sessions
    definitions: Definitions
    strategies: dict[str, dict[str, Any]]
    stops_targets: StopsTargets
    execution: Execution = Execution()
    testing: dict[str, Any]

    @field_validator("strategies")
    @classmethod
    def _known_variants(cls, v: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        unknown = set(v) - {"A1", "A2", "B1", "B2", "D1", "D2", "D3"}
        if unknown:
            raise ValueError(f"unknown strategy variants: {sorted(unknown)}")
        return v

    @model_validator(mode="after")
    def _build_period_inside_history(self) -> StrategyConfig:
        """A backtest can't start before the data we pull, so the two dates must agree."""
        period = self.testing.get("build_period")
        if period:
            build_start = date.fromisoformat(str(period[0]))
            if build_start < self.data.history_start:
                raise ValueError(f"testing.build_period starts {build_start}, before data.history_start "
                                 f"{self.data.history_start}")
        return self


class EnvSettings(BaseSettings):
    """Secrets and machine details from .env (or real environment variables)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str
    mt5_terminal_path: str | None = None
    mt5_login: int | None = None
    mt5_password: str | None = None
    mt5_server: str | None = None
    server_utc_offset_hours: float = 0.0
    xau_config_path: Path = Path("config/strategy_config.yaml")

    @field_validator("mt5_terminal_path", "mt5_password", "mt5_server", mode="before")
    @classmethod
    def _blank_is_none(cls, v: Any) -> Any:
        return None if v == "" else v

    @field_validator("mt5_login", mode="before")
    @classmethod
    def _blank_login(cls, v: Any) -> Any:
        return None if v in ("", None) else v


def load_strategy_config(path: str | Path) -> StrategyConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p.resolve()}")
    with p.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return StrategyConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_env() -> EnvSettings:
    return EnvSettings()  # type: ignore[call-arg]


def get_config() -> StrategyConfig:
    return load_strategy_config(get_env().xau_config_path)
