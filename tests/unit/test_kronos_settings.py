"""Unit tests for KronosSettings schema, validation, and backward-compatible persistence."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pa_agent.config.settings import (
    KronosSettings,
    Settings,
    collect_settings_secrets,
    load_settings,
    save_settings,
    validate_kronos_hf_endpoint,
    validate_kronos_local_model_dir,
)
from pa_agent.security import ENCRYPTED_PREFIX


def test_legacy_settings_json_without_kronos_loads_spec_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    legacy_payload = {
        "provider": {"model": "deepseek-flash", "base_url": "https://api.deepseek.com"},
        "general": {"analysis_bar_count": 120},
    }
    path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = load_settings(path)
    k = loaded.kronos
    assert k.model_size == "small"
    assert k.device == "auto"
    assert k.lookback == 400
    assert k.pred_len == 20
    assert k.sample_count == 10
    assert k.temperature == 1.0
    assert k.top_p == 0.9
    assert k.inject_into_analysis is False
    assert k.hf_endpoint == ""
    assert k.local_model_dir == ""


def test_kronos_settings_round_trip_stays_plaintext_and_non_secret(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    settings = Settings(
        kronos=KronosSettings(
            model_size="mini",
            device="mps",
            lookback=1024,
            pred_len=30,
            sample_count=15,
            temperature=0.8,
            top_p=0.95,
            inject_into_analysis=True,
            hf_endpoint="https://hf-mirror.com",
            local_model_dir="/opt/models/kronos",
        )
    )
    save_settings(settings, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["kronos"]["hf_endpoint"] == "https://hf-mirror.com"
    assert not raw["kronos"]["hf_endpoint"].startswith(ENCRYPTED_PREFIX)
    assert raw["kronos"]["local_model_dir"] == "/opt/models/kronos"
    assert not raw["kronos"]["local_model_dir"].startswith(ENCRYPTED_PREFIX)

    secrets = collect_settings_secrets(settings)
    assert "https://hf-mirror.com" not in secrets
    assert "/opt/models/kronos" not in secrets

    reloaded = load_settings(path)
    assert reloaded.kronos == settings.kronos


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_size": "giant"},
        {"device": "tpu"},
        {"lookback": 9},
        {"lookback": 2049},
        {"pred_len": 0},
        {"pred_len": 121},
        {"sample_count": 0},
        {"sample_count": 31},
        {"temperature": 0.0},
        {"temperature": 5.1},
        {"top_p": 0.0},
        {"top_p": 1.01},
    ],
)
def test_kronos_settings_rejects_out_of_bounds_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        KronosSettings(**kwargs)  # type: ignore[arg-type]


def test_validate_kronos_hf_endpoint_and_local_model_dir() -> None:
    assert validate_kronos_hf_endpoint("") is None
    assert validate_kronos_hf_endpoint("   ") is None
    assert validate_kronos_hf_endpoint("https://hf-mirror.com") is None
    assert validate_kronos_hf_endpoint("http://127.0.0.1:8080") is None

    assert validate_kronos_hf_endpoint("hf-mirror.com") is not None
    assert validate_kronos_hf_endpoint("ftp://hf-mirror.com") is not None
    assert validate_kronos_hf_endpoint("https://") is not None
    assert validate_kronos_hf_endpoint("https://hf-mirror.com\nX-Evil: 1") is not None
    assert validate_kronos_hf_endpoint("https://hf-mirror.com/\x00bad") is not None

    assert validate_kronos_local_model_dir("") is None
    assert validate_kronos_local_model_dir("/opt/models/kronos") is None
    assert validate_kronos_local_model_dir(r"D:\models\kronos") is None
    assert validate_kronos_local_model_dir("/tmp/bad\x00path") is not None
    assert validate_kronos_local_model_dir("/tmp/bad\npath") is not None
    assert validate_kronos_local_model_dir("/tmp/bad\x7fpath") is not None
