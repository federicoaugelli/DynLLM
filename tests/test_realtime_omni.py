from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import pytest
import websockets
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dynllm.backends import BackendRegistry, NsOmniBackend
from dynllm.core.config import BackendType, Lane, LeaseBackend, ModelConfig, Settings
from dynllm.core.gateway import build_registry
from dynllm.main import create_app


# ---------------------------------------------------------------------------
# Helpers: mock upstream ns-omni WebSocket server in a background thread
# ---------------------------------------------------------------------------


class _MockOmniServer:
    """Minimal real RFC6455 WebSocket server mimicking ns-omni."""

    def __init__(self, *, reject_busy: bool = False) -> None:
        self.reject_busy = reject_busy
        self.received: list[str | bytes] = []
        self.paths: list[str] = []
        self.port: int = 0
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop_fut: asyncio.Future[None] | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> int:
        self._thread.start()
        assert self._ready.wait(timeout=5.0), "mock ws server did not start"
        return self.port

    def stop(self) -> None:
        if self._stop_fut is not None and not self._stop_fut.done():
            self._loop.call_soon_threadsafe(self._stop_fut.set_result, None)
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        self._stop_fut = self._loop.create_future()

        def process_request(connection, request):
            self.paths.append(request.path)
            if self.reject_busy:
                return connection.respond(
                    503,
                    '{"error":{"type":"realtime_busy","message":"busy"}}\n',
                )
            return None

        async def handler(ws):
            await ws.send(
                json.dumps(
                    {
                        "type": "session.ready",
                        "model": "minicpm-o-5.5",
                        "sample_rate_in": 16000,
                        "sample_rate_out": 24000,
                        "sidecars_loaded": True,
                    }
                )
            )
            try:
                async for msg in ws:
                    self.received.append(msg)
                    if isinstance(msg, bytes):
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "slot.output",
                                    "slot_index": 0,
                                    "decision": "listen",
                                    "pcm_bytes_len": len(msg),
                                }
                            )
                        )
                    else:
                        data = json.loads(msg)
                        if data.get("type") == "session.start":
                            await ws.send(
                                json.dumps(
                                    {"type": "session.started", "system_tokens": 12}
                                )
                            )
                        elif data.get("type") == "input.slot":
                            has_audio = bool(data.get("audio_pcm16_b64"))
                            text_in = data.get("text") or ""
                            end_turn = text_in != "LONG_TURN"
                            if text_in == "CALL_TOOL":
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "slot.output",
                                            "slot_index": 0,
                                            "decision": "speak",
                                            "p_speak": 0.95,
                                            "text": "Un attimo.</think>",
                                            "end_of_turn": True,
                                            "n_spoken_tokens": 3,
                                            "n_audio_codes": 12,
                                            "sample_rate": 24000,
                                            "audio_pcm16_b64": "AAAA",
                                            "tool_calls": [
                                                {
                                                    "id": "call_rt_0_0",
                                                    "name": "ask_openbot",
                                                    "arguments": '{"agent":"codex","request":"status"}',
                                                }
                                            ],
                                            "timing_ms": {"total": 110.0},
                                        }
                                    )
                                )
                            elif text_in == "SILENT_TOOL":
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "slot.output",
                                            "slot_index": 0,
                                            "decision": "listen",
                                            "p_speak": 0.1,
                                            "text": "",
                                            "end_of_turn": False,
                                            "n_spoken_tokens": 0,
                                            "n_audio_codes": 0,
                                            "sample_rate": 24000,
                                            "audio_pcm16_b64": "",
                                            "tool_calls": [
                                                {
                                                    "id": "call_rt_silent_0",
                                                    "name": "ping_agent",
                                                    "arguments": "{}",
                                                }
                                            ],
                                            "timing_ms": {"total": 40.0},
                                        }
                                    )
                                )
                            else:
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "slot.output",
                                            "slot_index": 0,
                                            "decision": "speak",
                                            "p_speak": 0.95,
                                            "text": f"reply:{text_in or 'audio'}",
                                            "end_of_turn": end_turn,
                                            "n_spoken_tokens": 3,
                                            "n_audio_codes": 12,
                                            "sample_rate": 24000,
                                            "audio_pcm16_b64": "AAAA" if has_audio or data.get("generate_audio", True) else "",
                                            "timing_ms": {"total": 120.0},
                                        }
                                    )
                                )
                        elif data.get("type") == "input.barge_in":
                            await ws.send(json.dumps({"type": "barge_in.ack"}))
                        elif data.get("type") == "input.tool_response":
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "slot.output",
                                        "slot_index": 1,
                                        "decision": "speak",
                                        "p_speak": 1.0,
                                        "text": f"tool:{data.get('output', '')}",
                                        "end_of_turn": True,
                                        "n_spoken_tokens": 2,
                                        "n_audio_codes": 8,
                                        "sample_rate": 24000,
                                        "audio_pcm16_b64": "BBBB",
                                        "timing_ms": {"total": 80.0},
                                    }
                                )
                            )
                        elif data.get("type") == "ping":
                            await ws.send(json.dumps({"type": "pong"}))
                        elif data.get("type") == "echo_binary":
                            await ws.send(b"\x01\x02\x03\x04")
            except websockets.exceptions.ConnectionClosed:
                pass

        async with websockets.serve(
            handler,
            "127.0.0.1",
            0,
            process_request=process_request,
        ) as srv:
            self.port = srv.sockets[0].getsockname()[1]
            self._ready.set()
            await self._stop_fut


class _TrackingVRAM:
    def __init__(self, port: int, *, fail_acquire: bool = False) -> None:
        self.port = port
        self.fail_acquire = fail_acquire
        self.acquired: list[str] = []
        self.active: dict[str, int] = {}

    async def acquire(self, model: ModelConfig) -> int:
        if self.fail_acquire:
            raise RuntimeError("GPU busy")
        self.acquired.append(model.name)
        self.active[model.name] = self.active.get(model.name, 0) + 1
        return self.port

    async def decrement_active(self, model_name: str) -> None:
        self.active[model_name] = max(0, self.active.get(model_name, 0) - 1)


class _TrackingState:
    def __init__(self) -> None:
        self.touched: list[str] = []

    async def touch(self, model_name: str) -> None:
        self.touched.append(model_name)


# ---------------------------------------------------------------------------
# Backend & config validation
# ---------------------------------------------------------------------------


def test_registry_creates_ns_omni_backend(tmp_path: Path) -> None:
    settings = Settings(enabled_backends=[BackendType.ns_omni], models=[])
    registry = BackendRegistry(settings)
    backend = registry.create(BackendType.ns_omni)
    assert isinstance(backend, NsOmniBackend)
    assert backend.backend_type == BackendType.ns_omni
    assert backend.supports_vram_lease is True
    assert backend.supports_realtime is True

    pack = tmp_path / "MiniCPM-o-5_5-Compact-v1.strata"
    pack.write_bytes(b"STRATA")
    model = ModelConfig(
        name="minicpm-o-5.5",
        path=pack,
        backend=BackendType.ns_omni,
        vram_mb=15000,
        lane=Lane.big,
        lease=LeaseBackend.neutronstar,
        ns_max_seq=32768,
        ns_env={"NS3_Q35_KV": "f16"},
        extra_args=["--reserve-mb", "2600"],
    )
    backend._validate(model)
    cmd = backend._build_command(model, 9105, tmp_path)
    assert Path(cmd[0]).name == "ns-omni"
    assert cmd[cmd.index("--model") + 1] == str(pack)
    assert cmd[cmd.index("--port") + 1] == "9105"
    assert cmd[cmd.index("--max-seq") + 1] == "32768"
    assert cmd[-2:] == ["--reserve-mb", "2600"]


def test_realtime_capability_rejected_on_non_omni_backend() -> None:
    settings = Settings.model_validate(
        {
            "enabled_backends": ["neutronstar"],
            "models": [
                {
                    "name": "qwen4",
                    "path": "/models/qwen4.strata",
                    "backend": "neutronstar",
                    "vram_mb": 15000,
                    "chat": {
                        "context_window": 32000,
                        "max_output_tokens": 8192,
                        "allow": ["chat", "streaming", "realtime"],
                    },
                }
            ],
            "aliases": {"base": {"target": "qwen4"}},
            "clients": {
                "user": {
                    "credential_env": "USER_KEY",
                    "aliases": ["base"],
                    "allow": ["chat", "streaming", "realtime"],
                }
            },
        }
    )
    with pytest.raises(ValueError, match="realtime requires backend=ns_omni"):
        build_registry(settings)


# ---------------------------------------------------------------------------
# Gateway auth, catalog, and /v1/realtime WebSocket relay
# ---------------------------------------------------------------------------


def _gateway_config(tmp_path: Path) -> Path:
    env_file = tmp_path / "gw.env"
    env_file.write_text(
        "CLIENT_RT_KEY=rt-secret-key\n"
        "CLIENT_CHAT_KEY=chat-only-key\n"
        "ADMIN_KEY=admin-secret-key\n"
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
enabled_backends:
  - ns_omni
  - neutronstar
gateway_env_file: {env_file.name}
legacy_local_api: false
admin_credential_env: ADMIN_KEY
models:
  - name: minicpm-o-5.5
    path: /models/minicpm.strata
    backend: ns_omni
    model_type: llm
    vram_mb: 15000
    lane: big
    lease: neutronstar
    ns_max_seq: 32768
    chat:
      max_output_tokens: 8192
      allow: [chat, streaming, tools, usage, realtime]
  - name: qwen4
    path: /models/qwen4.strata
    backend: neutronstar
    model_type: llm
    vram_mb: 15000
    lane: big
    lease: neutronstar
    ns_max_seq: 32768
    chat:
      max_output_tokens: 8192
      allow: [chat, streaming, tools, usage]
aliases:
  realtime:
    target: minicpm-o-5.5
    context_window: 32000
    allow: [chat, streaming, tools, usage, realtime]
  base:
    target: qwen4
    context_window: 32000
clients:
  interactive:
    credential_env: CLIENT_RT_KEY
    aliases: [realtime, base]
    allow: [chat, streaming, tools, usage, realtime]
  chat_only:
    credential_env: CLIENT_CHAT_KEY
    aliases: [realtime, base]
    allow: [chat, streaming, tools, usage]
""".strip()
    )
    return cfg


def test_catalog_exposes_realtime_only_when_authorized(tmp_path: Path) -> None:
    app = create_app(str(_gateway_config(tmp_path)))
    client = TestClient(app)

    r_rt = client.get("/v1/catalog", headers={"Authorization": "Bearer rt-secret-key"})
    assert r_rt.status_code == 200
    models_rt = {m["id"]: m for m in r_rt.json()["models"]}
    assert models_rt["realtime"]["capabilities"]["realtime"] is True
    assert "realtime" not in models_rt["base"]["capabilities"]

    r_chat = client.get(
        "/v1/catalog", headers={"Authorization": "Bearer chat-only-key"}
    )
    assert r_chat.status_code == 200
    models_chat = {m["id"]: m for m in r_chat.json()["models"]}
    assert "realtime" not in models_chat["realtime"]["capabilities"]


def test_realtime_ws_auth_and_capability_gating(tmp_path: Path) -> None:
    app = create_app(str(_gateway_config(tmp_path)))
    vram = _TrackingVRAM(port=9999)
    app.state.vram_manager = vram
    app.state.state_manager = _TrackingState()
    client = TestClient(app)

    # Unauthenticated
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/realtime?model=realtime"):
            pass

    # Admin key (wrong scope)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={"Authorization": "Bearer admin-secret-key"},
        ):
            pass

    # Client lacking realtime capability
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={"Authorization": "Bearer chat-only-key"},
        ):
            pass

    # Non-omni model
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/v1/realtime?model=base",
            headers={"Authorization": "Bearer rt-secret-key"},
        ):
            pass

    # Missing model query param
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/v1/realtime",
            headers={"Authorization": "Bearer rt-secret-key"},
        ):
            pass

    # Stale revision
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={
                "Authorization": "Bearer rt-secret-key",
                "X-DynLLM-Revision": "bogus-rev",
            },
        ):
            pass

    # None of the rejected handshakes ever touched VRAMManager!
    assert vram.acquired == []


def test_realtime_ws_bidirectional_relay_and_cleanup(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        state = _TrackingState()
        app.state.vram_manager = vram
        app.state.state_manager = state
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime&duplex=1&protocol=omni",
            headers={"Authorization": "Bearer rt-secret-key"},
        ) as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "session.ready"
            # Physical model ID must be rewritten to public alias!
            assert ready["model"] == "realtime"
            assert vram.active["minicpm-o-5.5"] == 1

            # JSON text roundtrip
            ws.send_text(json.dumps({"type": "session.start", "system_prompt": "hi"}))
            started = json.loads(ws.receive_text())
            assert started == {"type": "session.started", "system_tokens": 12}

            # Binary PCM16 roundtrip (client -> upstream)
            pcm = b"\x00\x01" * 160
            ws.send_bytes(pcm)
            slot = json.loads(ws.receive_text())
            assert slot["type"] == "slot.output"
            assert slot["pcm_bytes_len"] == len(pcm)

            # Binary roundtrip (upstream -> client)
            ws.send_text(json.dumps({"type": "echo_binary"}))
            assert ws.receive_bytes() == b"\x01\x02\x03\x04"

        assert upstream.paths == ["/v1/realtime?duplex=1"]
        assert vram.active["minicpm-o-5.5"] == 0
        assert "minicpm-o-5.5" in state.touched
    finally:
        upstream.stop()


def test_realtime_ws_browser_subprotocol_auth(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        app.state.vram_manager = vram
        app.state.state_manager = _TrackingState()
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime&protocol=omni",
            subprotocols=["realtime", "openai-insecure-api-key.rt-secret-key"],
        ) as ws:
            assert ws.accepted_subprotocol == "realtime"
            ready = json.loads(ws.receive_text())
            assert ready["model"] == "realtime"
            ws.send_text(json.dumps({"type": "ping"}))
            assert json.loads(ws.receive_text()) == {"type": "pong"}

        assert vram.active["minicpm-o-5.5"] == 0
    finally:
        upstream.stop()


def test_realtime_ws_upstream_busy_returns_error_and_releases(tmp_path: Path) -> None:
    upstream = _MockOmniServer(reject_busy=True)
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        state = _TrackingState()
        app.state.vram_manager = vram
        app.state.state_manager = state
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={"Authorization": "Bearer rt-secret-key"},
        ) as ws:
            err = json.loads(ws.receive_text())
            assert err["type"] == "error"
            assert err["error"]["code"] == "realtime_busy"

        assert vram.active["minicpm-o-5.5"] == 0
        assert "minicpm-o-5.5" in state.touched
    finally:
        upstream.stop()


def test_realtime_ws_non_gateway_mode(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        cfg = tmp_path / "local.yaml"
        cfg.write_text(
            """
enabled_backends:
  - ns_omni
models:
  - name: minicpm-o-5.5
    alias: realtime
    path: /models/minicpm.strata
    backend: ns_omni
    vram_mb: 15000
""".strip()
        )
        app = create_app(str(cfg))
        vram = _TrackingVRAM(port=port)
        state = _TrackingState()
        app.state.vram_manager = vram
        app.state.state_manager = state
        client = TestClient(app)

        with client.websocket_connect("/v1/realtime?model=realtime&protocol=omni") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["model"] == "realtime"
            ws.send_text(json.dumps({"type": "ping"}))
            assert json.loads(ws.receive_text()) == {"type": "pong"}

        assert vram.active["minicpm-o-5.5"] == 0
    finally:
        upstream.stop()


# ---------------------------------------------------------------------------
# OpenAI Realtime API dialect (GA + Beta)
# ---------------------------------------------------------------------------


def test_openai_realtime_ga_audio_streaming_and_barge_in(tmp_path: Path) -> None:
    import base64

    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        state = _TrackingState()
        app.state.vram_manager = vram
        app.state.state_manager = state
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={"Authorization": "Bearer rt-secret-key"},
        ) as ws:
            created = json.loads(ws.receive_text())
            assert created["type"] == "session.created"
            assert created["session"]["model"] == "realtime"
            assert created["session"]["audio"]["output"]["format"]["rate"] == 24000

            # session.update -> upstream session.start + client session.updated
            ws.send_text(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "instructions": "Be brief.",
                            "output_modalities": ["text", "audio"],
                        },
                    }
                )
            )
            updated = json.loads(ws.receive_text())
            assert updated["type"] == "session.updated"
            assert updated["session"]["instructions"] == "Be brief."

            # Stream two 0.5s 24kHz PCM16 chunks (24,000 B each = 1.0s = 48,000 B)
            half_sec = base64.b64encode(b"\x01\x00" * 12000).decode("ascii")
            ws.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": half_sec}))
            ws.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": half_sec}))

            events = []
            while True:
                ev = json.loads(ws.receive_text())
                events.append(ev)
                if ev["type"] == "response.done":
                    break

            types = [e["type"] for e in events]
            assert "response.created" in types
            assert "response.output_audio.delta" in types
            assert "response.output_audio_transcript.delta" in types
            assert "response.output_audio.done" in types
            assert events[-1]["response"]["status"] == "completed"

            # Verify upstream received sample_rate=24000 input.slot
            slots = [json.loads(m) for m in upstream.received if isinstance(m, str) and '"input.slot"' in m]
            assert len(slots) == 1
            assert slots[0]["sample_rate"] == 24000

            # response.cancel -> upstream input.barge_in
            ws.send_text(json.dumps({"type": "response.cancel"}))
            ws.send_text(json.dumps({"type": "input_audio_buffer.clear"}))
            cleared = json.loads(ws.receive_text())
            assert cleared["type"] == "input_audio_buffer.cleared"

        assert any(isinstance(m, str) and '"input.barge_in"' in m for m in upstream.received)
        assert vram.active["minicpm-o-5.5"] == 0
    finally:
        upstream.stop()


def test_openai_realtime_beta_dialect_text_and_tool_output(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        app.state.vram_manager = vram
        app.state.state_manager = _TrackingState()
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={
                "Authorization": "Bearer rt-secret-key",
                "OpenAI-Beta": "realtime=v1",
            },
        ) as ws:
            created = json.loads(ws.receive_text())
            assert created["type"] == "session.created"
            assert created["session"]["input_audio_format"] == "pcm16"
            assert created["session"]["output_audio_format"] == "pcm16"

            # Turn-based conversation.item.create + response.create
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hello"}],
                        },
                    }
                )
            )
            item_ev = json.loads(ws.receive_text())
            assert item_ev["type"] == "conversation.item.created"

            ws.send_text(json.dumps({"type": "response.create"}))
            events = []
            while True:
                ev = json.loads(ws.receive_text())
                events.append(ev)
                if ev["type"] == "response.done":
                    break
            types = [e["type"] for e in events]
            # Beta event names!
            assert "response.audio.delta" in types
            assert "response.audio_transcript.delta" in types
            assert "response.audio.done" in types

            # function_call_output -> upstream input.tool_response
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": "42",
                        },
                    }
                )
            )
            tool_events = []
            while True:
                ev = json.loads(ws.receive_text())
                tool_events.append(ev)
                if ev["type"] == "response.done":
                    break
            transcripts = [
                e["delta"]
                for e in tool_events
                if e["type"] == "response.audio_transcript.delta"
            ]
            assert transcripts == ["tool:42"]

        assert vram.active["minicpm-o-5.5"] == 0
    finally:
        upstream.stop()


def test_openai_realtime_browser_subprotocol_beta(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        app.state.vram_manager = vram
        app.state.state_manager = _TrackingState()
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            subprotocols=[
                "realtime",
                "openai-beta.realtime-v1",
                "openai-insecure-api-key.rt-secret-key",
            ],
        ) as ws:
            assert ws.accepted_subprotocol == "realtime"
            created = json.loads(ws.receive_text())
            assert created["type"] == "session.created"
            assert created["session"]["input_audio_format"] == "pcm16"
    finally:
        upstream.stop()


def test_openai_realtime_duplex_tool_calls_and_sanitization(tmp_path: Path) -> None:
    upstream = _MockOmniServer()
    port = upstream.start()
    try:
        app = create_app(str(_gateway_config(tmp_path)))
        vram = _TrackingVRAM(port=port)
        app.state.vram_manager = vram
        app.state.state_manager = _TrackingState()
        client = TestClient(app)

        with client.websocket_connect(
            "/v1/realtime?model=realtime",
            headers={"Authorization": "Bearer rt-secret-key"},
        ) as ws:
            created = json.loads(ws.receive_text())
            assert created["type"] == "session.created"
            assert created["session"]["tools"] == []

            # Configure tools + large max_output_tokens (must NOT bloat per-slot max_speak_tokens!)
            ws.send_text(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "instructions": "Route to OpenBot.",
                            "max_output_tokens": 4096,
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "ask_openbot",
                                    "description": "Ask an OpenBot agent",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "agent": {"type": "string"},
                                            "request": {"type": "string"},
                                        },
                                        "required": ["agent", "request"],
                                    },
                                }
                            ],
                        },
                    }
                )
            )
            updated = json.loads(ws.receive_text())
            assert updated["type"] == "session.updated"
            assert len(updated["session"]["tools"]) == 1
            assert updated["session"]["tools"][0]["name"] == "ask_openbot"
            assert updated["session"]["max_output_tokens"] == 4096

            starts = [
                json.loads(m)
                for m in upstream.received
                if isinstance(m, str) and '"session.start"' in m
            ]
            assert len(starts) == 1
            assert starts[0]["enable_non_spoken"] is True
            assert starts[0]["tools"][0]["name"] == "ask_openbot"
            assert "max_speak_tokens" not in starts[0]

            # Spoken confirmation + tool call + stray </think> stripped
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "CALL_TOOL"}],
                        },
                    }
                )
            )
            assert json.loads(ws.receive_text())["type"] == "conversation.item.created"
            ws.send_text(json.dumps({"type": "response.create"}))

            events = []
            while True:
                ev = json.loads(ws.receive_text())
                events.append(ev)
                if ev["type"] == "response.done":
                    break

            transcripts = [
                e["delta"]
                for e in events
                if e["type"] == "response.output_audio_transcript.delta"
            ]
            assert transcripts == ["Un attimo."]
            fc_done = [
                e for e in events if e["type"] == "response.function_call_arguments.done"
            ]
            assert len(fc_done) == 1
            assert fc_done[0]["call_id"] == "call_rt_0_0"
            assert fc_done[0]["name"] == "ask_openbot"
            assert json.loads(fc_done[0]["arguments"]) == {
                "agent": "codex",
                "request": "status",
            }
            done_out = events[-1]["response"]["output"]
            assert [it["type"] for it in done_out] == ["message", "function_call"]

            # Return function_call_output with call_id + trailing empty response.create (deduped!)
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": "call_rt_0_0",
                            "output": "Build green",
                        },
                    }
                )
            )
            ws.send_text(json.dumps({"type": "response.create"}))
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.truncate",
                        "item_id": "item_1",
                        "content_index": 0,
                        "audio_end_ms": 500,
                    }
                )
            )

            seen_done = 0
            seen_trunc = False
            while not seen_trunc:
                ev = json.loads(ws.receive_text())
                if ev["type"] == "response.done":
                    seen_done += 1
                elif ev["type"] == "conversation.item.truncated":
                    seen_trunc = True
                    assert ev["item_id"] == "item_1"
            assert seen_done == 1

            tool_resps = [
                json.loads(m)
                for m in upstream.received
                if isinstance(m, str) and '"input.tool_response"' in m
            ]
            assert len(tool_resps) == 1
            assert tool_resps[0]["call_id"] == "call_rt_0_0"
            assert tool_resps[0]["output"] == "Build green"

            # Silent listen slot with tool call (no empty message item)
            ws.send_text(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "SILENT_TOOL"}],
                        },
                    }
                )
            )
            assert json.loads(ws.receive_text())["type"] == "conversation.item.created"
            ws.send_text(json.dumps({"type": "response.create"}))
            silent_evs = []
            while True:
                ev = json.loads(ws.receive_text())
                silent_evs.append(ev)
                if ev["type"] == "response.done":
                    break
            assert [it["type"] for it in silent_evs[-1]["response"]["output"]] == [
                "function_call"
            ]
            assert silent_evs[-1]["response"]["output"][0]["name"] == "ping_agent"

        assert vram.active["minicpm-o-5.5"] == 0
    finally:
        upstream.stop()
