from __future__ import annotations

import json
from pathlib import Path

import pytest

from dynllm.backends import BackendRegistry
from dynllm.backends.strata import StrataBackend
from dynllm.core.config import BackendType, ModelConfig, Settings


def _settings(*backends: BackendType) -> Settings:
    return Settings(enabled_backends=list(backends), models=[])


def _strata_model(tmp_path: Path, name: str = "qwen4-35b-a3b", **extra) -> ModelConfig:
    workspace = tmp_path / name
    (workspace / "pack" / "tokenizer").mkdir(parents=True)
    cfg = tmp_path / "strata.json"
    cfg.write_text(json.dumps({"engine": "strata", "exe": "/x/strata", "args": []}))
    return ModelConfig(
        name=name,
        path=workspace,
        backend=BackendType.strata,
        vram_mb=14500,
        strata_config=cfg,
        **extra,
    )


def test_registry_creates_strata_when_enabled() -> None:
    registry = BackendRegistry(_settings(BackendType.strata))
    backend = registry.create(BackendType.strata)
    assert isinstance(backend, StrataBackend)
    assert backend.backend_type == BackendType.strata


def test_command_flags(tmp_path: Path) -> None:
    backend = StrataBackend(binary="/opt/strata/run-server.sh")
    model = _strata_model(tmp_path)
    cmd = backend._build_command(model, 9150, tmp_path)

    assert cmd[:2] == ["/opt/strata/run-server.sh", "--engine"]
    assert cmd[2] == "strata"
    assert cmd[cmd.index("--config") + 1] == str(model.strata_config)
    assert cmd[cmd.index("--tokenizer") + 1] == str(
        Path(model.path) / "pack" / "tokenizer"
    )
    assert cmd[cmd.index("--port") + 1] == "9150"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"


def test_env_overrides_are_applied(tmp_path: Path) -> None:
    backend = StrataBackend(binary="/opt/strata/run-server.sh")
    model = _strata_model(tmp_path, strata_env={"STRATA_MIRROR_MIB": "0"})
    env = backend._build_env(model)
    assert env["STRATA_MIRROR_MIB"] == "0"


def test_missing_config_is_rejected(tmp_path: Path) -> None:
    backend = StrataBackend(binary="/opt/strata/run-server.sh")
    model = ModelConfig(
        name="qwen4-35b-a3b",
        path=tmp_path,
        backend=BackendType.strata,
        vram_mb=14500,
    )
    with pytest.raises(RuntimeError, match="no strata_config"):
        backend._validate(model)


def test_strata_fields_only_for_strata_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only supported for backend=strata"):
        ModelConfig(
            name="x",
            path=tmp_path,
            backend=BackendType.neutronstar,
            vram_mb=1000,
            strata_env={"A": "1"},
        )
