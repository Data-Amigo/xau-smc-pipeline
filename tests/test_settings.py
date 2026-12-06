import copy

import pytest
import yaml
from pydantic import ValidationError

from xau.settings import StrategyConfig, load_strategy_config


def raw(cfg):
    return copy.deepcopy(cfg.model_dump(mode="json"))


def test_repo_config_is_valid(cfg):
    assert cfg.account.starting_balance == 50
    assert cfg.account.risk_percent == 1.0
    assert cfg.account.sizing_mode == "strict"
    assert set(cfg.strategies) == {"A1", "A2", "B1", "B2", "D1", "D2", "D3"}
    assert [v for v, s in cfg.strategies.items() if s["enabled"]] == ["A1", "D1", "D2", "D3"]
    assert cfg.data.timeframes == ["H4", "H1", "M15", "M5"]


def test_balance_is_a_setting_not_code(cfg, tmp_path):
    d = raw(cfg)
    d["account"]["starting_balance"] = 1500
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    assert load_strategy_config(p).account.starting_balance == 1500


@pytest.mark.parametrize("section,key,value", [
    ("account", "starting_balance", -5),
    ("account", "sizing_mode", "yolo"),
    ("account", "risk_percent", 0),
    ("instrument", "min_lot", 0),
    ("data", "timeframes", ["M7"]),
])
def test_bad_values_are_rejected(cfg, section, key, value):
    d = raw(cfg)
    d[section][key] = value
    with pytest.raises(ValidationError):
        StrategyConfig.model_validate(d)


def test_unknown_variant_rejected(cfg):
    d = raw(cfg)
    d["strategies"]["Z9"] = {"enabled": True}
    with pytest.raises(ValidationError):
        StrategyConfig.model_validate(d)


def test_stop_limits_must_make_sense(cfg):
    d = raw(cfg)
    d["stops_targets"]["min_stop_atr"] = 4
    with pytest.raises(ValidationError):
        StrategyConfig.model_validate(d)


def test_typo_in_section_rejected(cfg):
    d = raw(cfg)
    d["acount"] = d.pop("account")
    with pytest.raises(ValidationError):
        StrategyConfig.model_validate(d)


def test_build_period_cannot_start_before_history_start(cfg):
    d = raw(cfg)
    d["testing"]["build_period"] = ["2020-01-01", "2024-12-31"]
    with pytest.raises(ValidationError, match="before data.history_start"):
        StrategyConfig.model_validate(d)


def test_data_window_matches_broker_history(cfg):
    assert str(cfg.data.history_start) == "2021-09-01"
    assert cfg.testing["build_period"][0] == "2021-09-01"
