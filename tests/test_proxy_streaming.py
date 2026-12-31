from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from dynllm.api import proxy


class _FakeResponse:
    def __init__(
        self, status_code: int, body: bytes, chunks: list[bytes], content_type: str
    ):
        self.status_code = status_code
        self._body = body
        self._chunks = chunks
        self.headers = {"content-type": content_type}

    async def aread(self) -> bytes:
        return self._body

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class _FakeStreamContext:
    def __init__(self, events: list[object], response: _FakeResponse) -> None:
        self._events = events
        self._response = response

    async def __aenter__(self) -> _FakeResponse:
        self._events.append("enter")
        return self._response

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._events.append("exit")


class _FakeClient:
    def __init__(self, events: list[object], response: _FakeResponse) -> None:
        self._events = events
        self._response = response

    def stream(self, method: str, url: str, **kwargs):
        self._events.append(("stream", method, url, kwargs["content"]))
        return _FakeStreamContext(self._events, self._response)

    async def aclose(self) -> None:
        self._events.append("close")


def _request():
    return SimpleNamespace(
        method="POST",
        headers={"accept": "text/event-stream"},
    )


@pytest.mark.asyncio
async def test_streaming_error_preserves_backend_status_and_body(monkeypatch) -> None:
    events: list[object] = []
    error = b'{"error":{"message":"context 0+35515 tokens exceeds capacity 32768"}}'
    response = _FakeResponse(
        status_code=400,
        body=error,
        chunks=[],
        content_type="application/json",
    )
    fake = _FakeClient(events, response)
    monkeypatch.setattr(proxy.httpx, "AsyncClient", lambda *a, **kw: fake)

    result = await proxy.forward_streaming_request(
        _request(), 9100, "v1/chat/completions", b"{}"
    )

    assert result.status_code == 400
    assert result.body == error
    assert result.media_type == "application/json"
    assert "exit" in events
    assert events[-1] == "close"


@pytest.mark.asyncio
async def test_streaming_success_pipes_backend_chunks(monkeypatch) -> None:
    events: list[object] = []
    chunks = [b"data: one\n\n", b"data: [DONE]\n\n"]
    response = _FakeResponse(
        status_code=200,
        body=b"".join(chunks),
        chunks=chunks,
        content_type="text/event-stream",
    )
    fake = _FakeClient(events, response)
    monkeypatch.setattr(proxy.httpx, "AsyncClient", lambda *a, **kw: fake)

    result = await proxy.forward_streaming_request(
        _request(), 9100, "v1/chat/completions", b"{}"
    )

    assert result.status_code == 200
    assert result.media_type == "text/event-stream"
    assert [chunk async for chunk in result.body_iterator] == chunks
    await result.background()
    assert events.count("close") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [None, "http.response.start", "http.response.body", "http.disconnect"]
)
async def test_stream_holds_model_until_done_or_disconnected(monkeypatch, failure):
    from starlette.requests import ClientDisconnect

    from dynllm.api import routes
    from dynllm.core.config import ModelConfig, Settings
    from dynllm.core.vram_manager import VRAMManager
    from dynllm.db.manager import StateManager

    model = ModelConfig(name="chat", path="/fake", backend="llamacpp", vram_mb=100)
    state = StateManager(":memory:")
    manager = VRAMManager(Settings(models=[model], total_vram_mb=100), state)
    backend = manager._registry.create(model.backend)

    async def start(model, port):
        pass

    async def ready(port, model, timeout):
        return True

    monkeypatch.setattr(backend, "preflight", lambda model: None)
    monkeypatch.setattr(backend, "start", start)
    monkeypatch.setattr(backend, "is_ready", ready)
    monkeypatch.setattr(manager._registry, "create", lambda kind: backend)
    monkeypatch.setattr(manager._ports, "_available", lambda port: True)
    events = []
    response = _FakeResponse(200, b"", [b"data: token\n\n"], "text/event-stream")
    monkeypatch.setattr(
        proxy.httpx, "AsyncClient", lambda *a, **kw: _FakeClient(events, response)
    )
    result = await routes._proxy_model_request(
        _request(),
        model_cfg=model,
        state=state,
        vram=manager,
        path="v1/chat/completions",
        stream=True,
        body=b"{}",
    )
    started = (await state.get("chat")).last_used_at
    assert manager.active_count("chat") == 1

    first_chunk = asyncio.Event()

    async def receive():
        await first_chunk.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("more_body", True):
            assert manager.active_count("chat") == 1
            with pytest.raises(RuntimeError):
                await manager.unload("chat")
        if message["type"] == failure:
            raise OSError("disconnected")
        if failure == "http.disconnect" and message["type"] == "http.response.body":
            first_chunk.set()
            await asyncio.Event().wait()

    try:
        version = "2.3" if failure == "http.disconnect" else "2.4"
        async with asyncio.timeout(2):
            await result(
                {"type": "http", "asgi": {"spec_version": version}}, receive, send
            )
    except ClientDisconnect:
        assert failure
    assert events.count("close") == events.count("exit") == 1
    assert manager.active_count("chat") == 0
    assert (await state.get("chat")).last_used_at > started
