# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise direct and relay configuration with isolated startup inputs."""

import os
import subprocess
import sys
from math import isfinite
from pathlib import Path

import pytest
from dotenv.parser import parse_stream
from pydantic import ValidationError

from mcp_server_phytomni.config import settings
from mcp_server_phytomni.config.defaults import DeepGenomeConfig
from mcp_server_phytomni.config.required_env import (
    REQUIRED_DEPLOYMENT_FIELDS,
    REQUIRED_OPERATOR_SECRET_FIELDS,
    REQUIRED_OUTBOUND_FIELDS,
)

pytestmark = pytest.mark.unit

_CONFIG_DIR = Path(__file__).parents[3] / "src/mcp_server_phytomni/config"
_DIRECT = ".env.example"
_RELAY = ".env.customer.example"
_WAIT = "OUTBOUND_POOL_WAIT_WARN_SECONDS"
_DIRECT_VALUES = {
    **{key: "test-endpoint" for key in REQUIRED_DEPLOYMENT_FIELDS},
    **{key: "test-placeholder" for key in REQUIRED_OPERATOR_SECRET_FIELDS},
    "CSS_URL": "https://css.invalid",
    "APP_ID": '{"small":"test-app"}',
}
_RELAY_VALUES = {
    "PHYTOMNI_RELAY_MODE": "1",
    "PHYTOMNI_RELAY_BASE_URL": "https://relay.invalid",
    "PHYTOMNI_RELAY_USER_ID": "test-tenant",
    "PHYTOMNI_RELAY_API_KEY": "test-relay-key",
}
_POOLS = {name: "2" for name in REQUIRED_OUTBOUND_FIELDS} | {_WAIT: "0.25"}


@pytest.fixture(name="startup_file")
def _startup_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Exclude host aliases, pytest seeds and all checkout file sources."""
    path = tmp_path / "startup.env"
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(settings, "ENV_PATH", path)
    monkeypatch.setattr(settings, "ENCRYPTED_ENV_PATH", tmp_path / "sealed")
    monkeypatch.setattr(settings, "LICENSE_KEY_PATH", tmp_path / "license")
    # SensitiveConfig captures the original ENV_PATH at class definition.
    monkeypatch.setitem(
        settings.SensitiveConfig.model_config, "env_file", path
    )
    return path


def _template_inputs(path: Path, *, relay: bool) -> dict[str, str]:
    """Validate before dotenv collapses keys; keep non-placeholder settings."""
    required = _RELAY_VALUES if relay else _DIRECT_VALUES
    replacements = required | {
        "CITATION_DB_PATH": "test-citations.sqlite",
        "PHYTOMNI_LICENSE_KEY": "test-license",
    }
    values: dict[str, str] = {}
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for binding in parse_stream(stream):
            assert not binding.error, binding.original.line
            key = binding.key
            if key is None:
                continue
            name = key.upper().removeprefix("PHYTOMNI_")
            assert name not in seen and name != "TESTING", key
            seen.add(name)
            raw = binding.value or ""
            if key in required or name in REQUIRED_OUTBOUND_FIELDS:
                assert raw.strip(), key
            if name == "RELAY_MODE":
                assert relay and raw == "1"
            if relay:
                assert name not in _DIRECT_VALUES, key
                assert name not in {"ACCESSKEYID", "SECRETACCESSKEY"}, key
            values[key] = replacements.get(key, raw)
    assert set(required) | set(REQUIRED_OUTBOUND_FIELDS) <= values.keys()
    return values


def _load(path: Path, values: dict[str, str]) -> settings.SensitiveConfig:
    path.write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    return settings.get_sensitive_config()


@pytest.mark.parametrize("extra", ["CSS_URL=", "PHYTOMNI_CSS_URL=other"])
def test_template_rejects_shadowed_inputs(tmp_path: Path, extra: str) -> None:
    """A second value or alias must not shadow an earlier input."""
    source = (_CONFIG_DIR / _DIRECT).read_text(encoding="utf-8")
    path = tmp_path / "synthetic.env"
    path.write_text(source + "\n" + extra, encoding="utf-8")
    with pytest.raises(AssertionError, match="CSS_URL"):
        _template_inputs(path, relay=False)


@pytest.mark.parametrize("template", [_DIRECT, _RELAY])
def test_template_starts_with_explicit_pools(
    startup_file: Path, template: str
) -> None:
    """Both modes need local budgets; only direct needs operator data."""
    relay = template == _RELAY
    values = _template_inputs(_CONFIG_DIR / template, relay=relay)
    sensitive = _load(startup_file, values)
    config = DeepGenomeConfig()

    for name in REQUIRED_OUTBOUND_FIELDS:
        raw = values[name]
        if name == _WAIT:
            threshold = float(raw)
            assert isfinite(threshold) and threshold > 0
            assert threshold == config.OUTBOUND_POOL_WAIT_WARN_SECONDS
        else:
            assert getattr(config, name) == int(raw) >= 0, name
    assert config.RELAY_MODE is relay
    for name in REQUIRED_DEPLOYMENT_FIELDS:
        assert bool(getattr(config, name)) is not relay, name
    for name in REQUIRED_OPERATOR_SECRET_FIELDS:
        assert bool(getattr(sensitive, name)) is not relay, name
    if relay:
        assert config.RELAY_BASE_URL == "https://relay.invalid"
        assert config.RELAY_USER_ID == "test-tenant"
        assert sensitive.RELAY_API_KEY.get_secret_value() == "test-relay-key"


@pytest.mark.parametrize("template", [_DIRECT, _RELAY])
def test_clean_process_accepts_only_template_inputs(
    tmp_path: Path, template: str
) -> None:
    """Check direct injection without inheriting test or operator values."""
    relay = template == _RELAY
    values = _template_inputs(_CONFIG_DIR / template, relay=relay)
    # Guard only the package's import-time dotenv lookup. Exercise the
    # normal loader after redirecting all file sources to an empty cwd.
    probe = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from mcp_server_phytomni.config import settings
settings.ENV_PATH = Path("missing.env")
settings.ENCRYPTED_ENV_PATH = Path("missing.encrypted")
settings.LICENSE_KEY_PATH = Path("missing.license")
settings.SensitiveConfig.model_config["env_file"] = None
del os.environ["PHYTOMNI_TESTING"]
from mcp_server_phytomni.config.defaults import ApiConfig, DeepGenomeConfig
settings.get_sensitive_config()
ApiConfig()
print(DeepGenomeConfig().RELAY_MODE)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(_CONFIG_DIR.parents[1])],
        cwd=tmp_path,
        env={"PHYTOMNI_TESTING": "1"} | values,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert result.stdout.strip() == str(relay)


def test_direct_startup_requires_operator_secrets(startup_file: Path) -> None:
    """Direct mode cannot borrow pytest credentials or relay defaults."""
    values = _POOLS | _DIRECT_VALUES
    for name in REQUIRED_OPERATOR_SECRET_FIELDS:
        del values[name]
    with pytest.raises(ValidationError) as caught:
        _load(startup_file, values)
    assert {error["loc"] for error in caught.value.errors()} == {
        (name,) for name in REQUIRED_OPERATOR_SECRET_FIELDS
    }


@pytest.mark.parametrize("relay", [False, True], ids=["direct", "relay"])
@pytest.mark.parametrize(
    ("name", "value"),
    [
        (name, value)
        for name in REQUIRED_OUTBOUND_FIELDS
        for value in (None, "", "invalid", "-1")
    ]
    + [(name, "1.5") for name in REQUIRED_OUTBOUND_FIELDS if name != _WAIT]
    + [(_WAIT, value) for value in ("0", "NaN", "inf")],
)
def test_startup_rejects_one_bad_pool_setting(
    startup_file: Path, relay: bool, name: str, value: str | None
) -> None:
    """Neither mode can omit a budget or supply an invalid one."""
    values = _POOLS | (_RELAY_VALUES if relay else _DIRECT_VALUES)
    if value is None:
        del values[name]
    else:
        values[name] = value
    _load(startup_file, values)

    with pytest.raises(ValidationError) as caught:
        DeepGenomeConfig()
    assert [error["loc"] for error in caught.value.errors()] == [(name,)]
