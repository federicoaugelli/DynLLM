"""Lifecycle regressions with the real SQLite ledger and no model weights."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import sys
from unittest.mock import AsyncMock

import pytest

from dynllm.backends import LlamaCppBackend, OpenVINOBackend
from dynllm.core.config import BackendConfig, ModelConfig, Settings
from dynllm.core.vram_manager import VRAMManager
from dynllm.db.manager import StateManager
from dynllm.db.models import ModelStatus


def model(name="chat", mb=100, **kwargs):
    return ModelConfig(
        name=name, backend="llamacpp", path="/fake", vram_mb=mb, **kwargs
    )


@pytest.fixture
def setup_manager(monkeypatch):
    state = StateManager(":memory:")
    manager = VRAMManager(Settings(total_vram_mb=100), state)
    backend = LlamaCppBackend()
    monkeypatch.setattr(backend, "preflight", lambda model: None)
    monkeypatch.setattr(backend, "start", AsyncMock())
    monkeypatch.setattr(backend, "stop", AsyncMock())
    monkeypatch.setattr(backend, "is_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(manager._registry, "create", lambda kind: backend)
    monkeypatch.setattr(manager._ports, "_available", lambda port: True)
    return manager, state, backend


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["start", "is_ready", "set_loaded"])
async def test_failed_load_rolls_back_and_can_retry(setup_manager, monkeypatch, stage):
    manager, state, backend = setup_manager
    obj = state if stage == "set_loaded" else backend
    with monkeypatch.context() as patch:
        patch.setattr(obj, stage, AsyncMock(side_effect=ValueError("broken")))
        with pytest.raises(RuntimeError, match="broken"):
            await manager.ensure_loaded(model())

    backend.stop.assert_awaited_once()
    assert manager.get_instance("chat") is None
    assert (await state.get("chat")).status == ModelStatus.error
    await manager.ensure_loaded(model())
    assert (await state.get("chat")).status == ModelStatus.loaded


@pytest.mark.asyncio
async def test_cancel_during_readiness_reaps_backend(setup_manager):
    manager, state, backend = setup_manager
    waiting = asyncio.Event()

    async def stalled(*args):
        waiting.set()
        await asyncio.Event().wait()

    backend.is_ready.side_effect = stalled
    request = asyncio.create_task(manager.acquire(model()))
    await waiting.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    backend.stop.assert_awaited_once()
    assert manager.active_count("chat") == 0
    assert (await state.get("chat")).status == ModelStatus.error


@pytest.mark.asyncio
async def test_cancel_during_unload_still_cleans_up(setup_manager):
    manager, state, backend = setup_manager
    await manager.ensure_loaded(model())
    stopping = asyncio.Event()
    finished = asyncio.Event()

    async def slow_stop():
        stopping.set()
        await asyncio.sleep(0)
        finished.set()

    backend.stop.side_effect = slow_stop
    request = asyncio.create_task(manager.unload("chat"))
    await stopping.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert finished.is_set()
    assert manager.get_instance("chat") is None
    assert (await state.get("chat")).status == ModelStatus.unloaded


@pytest.mark.asyncio
async def test_stop_failure_keeps_vram_reserved_until_retry(setup_manager):
    manager, state, backend = setup_manager
    await manager.ensure_loaded(model())
    backend.stop.side_effect = OSError("stop failed")
    with pytest.raises(RuntimeError, match="stop failed"):
        await manager.ensure_loaded(model("second"))
    assert manager.get_instance("chat") is backend
    assert (await manager.vram_summary())["free_mb"] == 0
    assert await state.total_loaded_vram() == 100
    assert await manager.get_port("chat") is None
    assert await state.get("second") is None
    backend.stop.side_effect = None
    await manager.unload("chat")
    assert (await manager.vram_summary())["free_mb"] == 100


@pytest.mark.asyncio
async def test_idle_snapshot_cannot_evict_newer_request(setup_manager):
    manager, state, backend = setup_manager
    await manager.ensure_loaded(model())
    snapshot = await state.get("chat")
    await manager.acquire(model())
    await manager.unload_if_idle(await state.get("chat"))
    await manager.decrement_active("chat")
    await manager.unload_if_idle(snapshot)
    backend.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversized_load_does_not_evict_anything(setup_manager):
    manager, state, backend = setup_manager
    await manager.ensure_loaded(model())
    with pytest.raises(RuntimeError, match="Not enough VRAM"):
        await manager.ensure_loaded(model("too-big", 101))
    backend.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_allocator_skips_live_and_externally_bound_ports(monkeypatch):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        port = other.getsockname()[1]
        other.listen()
        settings = Settings(
            backend=BackendConfig(port_range_start=port, port_range_end=port)
        )
        manager = VRAMManager(settings, StateManager(":memory:"))
        backend = LlamaCppBackend()
        monkeypatch.setattr(backend, "preflight", lambda model: None)
        monkeypatch.setattr(backend, "start", AsyncMock())
        monkeypatch.setattr(backend, "is_ready", AsyncMock(return_value=True))
        monkeypatch.setattr(manager._registry, "create", lambda kind: backend)
        with pytest.raises(RuntimeError, match="port"):
            await manager.ensure_loaded(model())

    assert await manager.ensure_loaded(model()) == port
    with pytest.raises(RuntimeError, match="port"):
        await manager.ensure_loaded(model("second"))
    await manager.unload("chat")
    assert await manager.ensure_loaded(model("second")) == port


def test_reject_inconsistent_cpu_and_allocator_settings():
    with pytest.raises(ValueError):
        BackendConfig(port_range_start=9200, port_range_end=9199)
    with pytest.raises(ValueError):
        Settings(models=[model(), model()])
    with pytest.raises(ValueError):
        ModelConfig(
            name="draft",
            path="/x",
            backend="openvino",
            lane="cpu",
            vram_mb=0,
            draft_model="/draft",
            draft_model_vram_mb=100,
        )
    assert model(mb=0, lane="cpu").n_gpu_layers == 0


@pytest.mark.asyncio
async def test_restart_forgets_in_process_and_dead_rows_and_rejects_recycled_pid():
    state = StateManager(":memory:")
    manager = VRAMManager(Settings(models=[model()]), state)
    for name, pid in (("chat", os.getpid()), ("filter", 0), ("dead", 2**31 - 1)):
        await state.set_loading(name, "llamacpp", 100)
        await state.set_loaded(name, pid, 9100, 1)
    await manager.recover_backends()
    assert await state.get_loaded() == []
    assert (await state.get("dead")).status == ModelStatus.unloaded
    assert (await state.get("filter")).status == ModelStatus.unloaded
    assert await manager.get_port("chat") is None
    with pytest.raises(RuntimeError, match="Cannot verify"):
        await manager.ensure_loaded(model())
    assert (await manager.vram_summary())["used_mb"] == 100


@pytest.mark.asyncio
async def test_recover_live_server_and_detect_later_crash(tmp_path, monkeypatch):

    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        pytest.skip("recovery requires Linux pidfds")

    class Sleeper(LlamaCppBackend):
        def _validate(self, model):
            pass

        def _build_command(self, model, port, workdir):
            return [
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
                "--port",
                str(port),
            ]

        async def is_ready(self, port, model, timeout):
            return True

    settings = Settings(models=[model("org/chat")])
    state = StateManager(tmp_path / "test.db")
    first = VRAMManager(settings, state)
    second = VRAMManager(settings, state)
    cfg = settings.models[0]
    for manager in (first, second):
        monkeypatch.setattr(
            manager._registry, "create", lambda kind: Sleeper(sys.executable)
        )
    try:
        port = await first.ensure_loaded(cfg)
        proc = first.get_instance(cfg.name)._proc
        await second.recover_backends()
        assert await second.ensure_loaded(cfg) == port
        assert second.get_instance(cfg.name).pid == proc.pid
        await second.unload(cfg.name)
        await asyncio.wait_for(proc.wait(), 2)
        assert (await state.get(cfg.name)).status == ModelStatus.unloaded

        port = await second.ensure_loaded(cfg)
        proc = second.get_instance(cfg.name)._proc
        proc.kill()
        await proc.wait()
        assert await second.get_port(cfg.name) is None
        assert await second.ensure_loaded(cfg) != port
        assert second.get_instance(cfg.name).pid != proc.pid
    finally:
        await second.unload_all()
        if first.get_instance(cfg.name):
            await first.get_instance(cfg.name).stop()


@pytest.mark.asyncio
async def test_missing_model_does_not_evict_resident_backend(
    setup_manager, monkeypatch, tmp_path
):
    manager, state, backend = setup_manager
    await manager.ensure_loaded(model())
    monkeypatch.setattr(manager._registry, "create", lambda kind: LlamaCppBackend())
    incoming = model("missing")
    incoming.path = tmp_path / "missing.gguf"
    with pytest.raises(RuntimeError, match="Model file not found"):
        await manager.ensure_loaded(incoming)
    backend.stop.assert_not_awaited()
    assert await manager.get_port("chat") is not None


def test_ovms_per_model_override_works_without_global_binary(tmp_path):

    backend = OpenVINOBackend(str(tmp_path / "missing-ovms"))
    cfg = ModelConfig(
        name="ov",
        backend="openvino",
        ovms_binary=sys.executable,
        vram_mb=0,
        lane="cpu",
        path=tmp_path,
    )
    backend.preflight(cfg)
    assert backend._build_command(cfg, 9100, tmp_path)[0] == sys.executable


def test_http_lifecycle_with_real_backend_process(tmp_path):
    """Run a local OpenAI-compatible stub through the production proxy."""
    from fastapi.testclient import TestClient

    from dynllm.main import create_app

    if os.name != "posix":
        pytest.skip("requires a POSIX executable script")
    server = tmp_path / "test-server"
    server.write_text(
        f"#!{sys.executable}\n"
        """import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if body.get('stream') else "application/json")
        self.end_headers()
        if body.get("stream"):
            self.wfile.write(b"data: [DONE]\\n\\n")
        else:
            self.wfile.write(b'{"ok": true}')
port = int(sys.argv[sys.argv.index('--port') + 1])
HTTPServer(('127.0.0.1', port), Handler).serve_forever()
"""
    )
    server.chmod(0o700)
    config = tmp_path / "config.yaml"
    config.write_text(f"""
backend:
  llamacpp_binary: {server}
db_path: {tmp_path / "state.db"}
models:
  - name: chat
    backend: llamacpp
    path: {tmp_path}
    vram_mb: 100
preload_models: [chat]
""")
    app = create_app(str(config))
    with TestClient(app) as client:
        assert client.get("/admin/vram").json()["used_mb"] == 100
        proc = app.state.vram_manager.get_instance("chat")._proc
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
        assert client.post("/v1/chat/completions", json=body).json() == {"ok": True}
        body["stream"] = True
        resp = client.post("/v1/chat/completions", json=body)
        assert resp.content == b"data: [DONE]\n\n"
        assert app.state.vram_manager.active_count("chat") == 0
    assert proc.returncode is not None
    assert asyncio.run(app.state.state_manager.get_loaded()) == []


@pytest.mark.asyncio
async def test_concurrent_requests_share_a_single_load_and_block_eviction(
    setup_manager,
):
    manager, state, backend = setup_manager
    pending = asyncio.Event()
    ready = asyncio.Event()

    async def slow_start(*args):
        pending.set()
        await ready.wait()

    backend.start.side_effect = slow_start
    first = asyncio.create_task(manager.acquire(model()))
    await pending.wait()
    second = asyncio.create_task(manager.acquire(model()))
    competing = asyncio.create_task(manager.acquire(model("second")))
    ready.set()
    ports = await asyncio.gather(first, second)
    assert ports[0] == ports[1]
    with pytest.raises(RuntimeError, match="Busy models"):
        await competing
    backend.start.assert_awaited_once()
    assert manager.active_count("chat") == 2
    await manager.decrement_active("chat")
    with pytest.raises(RuntimeError, match="busy"):
        await manager.unload("chat")
    backend.stop.assert_not_awaited()
    await manager.decrement_active("chat")
    await manager.unload("chat")
    backend.stop.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout, expected", [(False, 502), (True, 504)])
async def test_upstream_transport_failure_releases_request(
    setup_manager, monkeypatch, timeout, expected
):
    import httpx
    from fastapi import HTTPException
    from dynllm.api import routes

    manager, state, _ = setup_manager
    error = httpx.ReadTimeout("timeout") if timeout else httpx.ConnectError("refused")
    monkeypatch.setattr(routes, "forward_request", AsyncMock(side_effect=error))
    with pytest.raises(HTTPException) as exc:
        await routes._proxy_model_request(
            None,
            model_cfg=model(),
            vram=manager,
            state=state,
            path="v1/chat/completions",
            body=b"{}",
        )
    assert exc.value.status_code == expected
    assert manager.active_count("chat") == 0
