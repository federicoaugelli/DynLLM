"""Authenticated ASGI gateway through real HTTPX clients with a simulated provider."""

import asyncio
import json
import re
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from dynllm.api import proxy, routes
from dynllm.backends.privacy_filter import PrivacyFilterBackend
from dynllm.main import create_app

CHAT = "/v1/chat/completions"
AUTH = {"Authorization": "Bearer test-client"}
BOT = {"Authorization": "Bearer automation"}
TURN = {"model": "pro", "messages": [{"role": "user", "content": "Hi"}]}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CLOUD_URL", ""),
        ("CLOUD_URL", "http://cloud.invalid/v1"),
        ("CLOUD_URL", "https://user:pass@cloud.invalid"),
        ("CLOUD_URL", "https://cloud.invalid/api?key=hidden"),
        ("BOT_KEY", "test-client"),
        ("UPSTREAM_KEY", "automation"),
        ("UPSTREAM_KEY", ""),
        ("ADMIN_KEY", "bad\nheader"),
    ],
)
def test_config_errors_hide_secrets(gateway_app, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError) as error:
        gateway_app()
    assert not value or value not in str(error.value)


def test_discovery_and_isolation(gateway_app, upstream):
    calls, _, providers = upstream
    app = gateway_app()
    with TestClient(app) as client:
        # Discovery and cloud calls must not need any local resources.
        app.state.vram_manager = app.state.state_manager = object()
        assert client.get("/v1/models").status_code == 401
        assert (
            client.post(
                CHAT, headers={"Authorization": "Bearer provider-only"}, json=TURN
            ).status_code
            == 401
        )
        assert (
            client.post(
                CHAT, headers=[*AUTH.items(), *BOT.items()], json=TURN
            ).status_code
            == 401
        )
        assert client.get("/admin/models", headers=BOT).status_code == 403
        assert client.get("/v2/models/local", headers=AUTH).status_code == 403
        assert client.post("/v1/responses", headers=AUTH, json=TURN).status_code == 403
        assert (
            client.post(
                "/v1/completions",
                headers={"Authorization": "Bearer local-services"},
                json={"model": "local", "prompt": "hi"},
            ).status_code
            == 404
        )
        assert (
            client.get("/v1/catalog", headers=BOT | {"X-Client": "test"}).status_code
            == 200
        )
        assert [
            m["id"] for m in client.get("/v1/models", headers=BOT).json()["data"]
        ] == ["pro"]
        view = client.get("/v1/catalog", headers=AUTH)
        assert [m["id"] for m in view.json()["models"]] == ["pro", "mini", "base"]
        assert view.json()["models"][0]["capabilities"]["reasoning_efforts"] == [
            "low",
            "high",
        ]
        for private in (
            "glm",
            "cloud.example",
            "provider-only",
            "test-client",
            "/private",
            "CLOUD_URL",
        ):
            assert private not in view.text
        cache = {"If-None-Match": view.headers["etag"]}
        assert client.get("/v1/catalog", headers=AUTH | cache).status_code == 304
        assert client.get("/v1/catalog", headers=BOT | cache).status_code == 200
        stale = BOT | {"X-DynLLM-Revision": view.json()["revision"]}
        assert client.post(CHAT, json=TURN, headers=stale).status_code == 409
        for model in ["local", "base", "glm54", "glm-5.4"]:
            assert (
                client.post(CHAT, json=TURN | {"model": model}, headers=BOT).status_code
                == 404
            )
        assert (
            client.post(CHAT, json=TURN | {"stream": True}, headers=BOT).status_code
            == 403
        )
        assert (
            client.post(
                CHAT, json=TURN | {"base_url": "https://invalid"}, headers=AUTH
            ).status_code
            == 400
        )
        assert (
            client.post(
                CHAT, json=TURN, headers=AUTH | {"X-DynLLM-Privacy": "on"}
            ).status_code
            == 503
        )
        assert not calls
        assert not providers[0].is_closed
    assert providers[0].is_closed


def test_remote_chat_wire_and_pool(gateway_app, gateway_config, upstream):
    calls, replies, providers = upstream
    gateway_config["remote_models"][0]["output_token_field"] = "max_completion_tokens"
    app = gateway_app()
    with TestClient(app) as client:
        app.state.vram_manager = app.state.state_manager = object()
        revision = client.get("/v1/catalog", headers=AUTH).json()["revision"]
        messages = [
            {"role": "system", "content": "A"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{ "x": "à" }'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call", "content": "B"},
        ]
        for headers in [AUTH, BOT]:
            replies.append(
                httpx.Response(
                    200,
                    json={
                        "model": "glm-5.4",
                        "choices": [{"message": {"content": "yes"}}],
                        "usage": {"total_tokens": 6},
                    },
                    headers={"set-cookie": "SID=private", "X-Internal": "private"},
                )
            )
            body = TURN
            if headers == AUTH:
                body = TURN | {
                    "messages": messages,
                    "max_tokens": 15,
                    "reasoning_effort": "high",
                }
                headers = headers | {"X-DynLLM-Revision": revision}
            response = client.post(
                CHAT,
                json=body,
                headers=headers
                | {
                    "X-API-Key": "unsafe",
                    "cookie": "session=client",
                    "X-Base-URL": "http://bad",
                },
            )
            assert response.status_code == 200
            assert response.json()["model"] == "pro"
            assert response.json()["usage"]["total_tokens"] == 6
            assert (
                "x-internal" not in response.headers
                and "set-cookie" not in response.headers
            )
        assert len(providers) == 1
        assert len(calls) == 2
        for call in calls:
            assert (
                str(call.url) == "https://cloud.example.invalid/api/v1/chat/completions"
            )
            assert call.headers["authorization"] == "Bearer provider-only"
            assert (
                not {"x-api-key", "cookie", "x-base-url", "x-dynllm-revision"}
                & call.headers.keys()
            )
            assert json.loads(call.content)["model"] == "glm-5.4"
        data = json.loads(calls[0].content)
        assert data["messages"] == messages
        assert data["max_completion_tokens"] == 15 and "max_tokens" not in data
        assert data["reasoning_effort"] == "high"
        assert json.loads(calls[1].content)["max_completion_tokens"] == 512


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    async def aclose(self):
        self.closed = True


def sse(stream):
    return httpx.Response(
        200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=stream
    )


def test_fragmented_sse(gateway_app, upstream):
    calls, replies, _ = upstream
    raw = (
        ":keepalive\r\n\r\nevent: message\r\n"
        'data: {"model":"glm",\r\ndata: "choices":[{"delta":{"reasoning_content":"perché"}}]}\r\n\r\n'
        'data: {"model":"glm","choices":[{"delta":{"tool_calls":[{"function":{"arguments":"{"}}]}}]}\n\n'
        'data: {"usage":{"total_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    ).encode()
    chunks = Chunks([raw[i : i + 1] for i in range(len(raw))])
    replies.append(sse(chunks))
    with TestClient(gateway_app()) as client:
        response = client.post(
            CHAT,
            headers=AUTH,
            json=TURN
            | {
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": [{"type": "function", "function": {"name": "foo"}}],
            },
        )
    assert len(calls) == 1 and chunks.closed
    assert response.text.startswith(":keepalive\n\nevent: message\n")
    assert response.text.endswith("data: [DONE]\n\n")
    parts = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    a, b, c = map(json.loads, parts[:-1])
    assert a["model"] == b["model"] == "pro"
    assert a["choices"][0]["delta"]["reasoning_content"] == "perché"
    assert b["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == "{"
    assert c == {"usage": {"total_tokens": 5}}


def test_provider_failures_are_not_retried(gateway_app, upstream):
    calls, replies, _ = upstream
    replies += [
        httpx.Response(
            429, json={"error": {"code": "slow"}}, headers={"retry-after": "9"}
        ),
        httpx.Response(307, headers={"Location": "https://elsewhere.invalid/"}),
        httpx.ReadTimeout("secret"),
        httpx.ConnectError("secret"),
        httpx.PoolTimeout("secret"),
        sse(Chunks([b'data: {"model":"glm"}\n\n', httpx.ReadTimeout("secret")])),
    ]
    with TestClient(gateway_app()) as client:
        for index, status in enumerate([429, 502, 504, 502, 503, 200]):
            result = client.post(CHAT, headers=AUTH, json=TURN | {"stream": True})
            assert result.status_code == status and "secret" not in result.text
            assert len(calls) == index + 1
            if status == 429:
                assert result.json()["error"]["code"] == "slow"
                assert result.headers["retry-after"] == "9"
            if status == 200:
                assert "upstream_timeout" in result.text and "[DONE]" not in result.text


def test_local_alias_routing(gateway_app, upstream, monkeypatch):
    app = gateway_app()
    bodies = []

    async def send(request, port, path, body):
        assert port == 9123 and path == "v1/chat/completions"
        assert "authorization" not in proxy._forward_headers(request)
        bodies.append(json.loads(body))
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", send)
    with TestClient(app) as client:
        manager = app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9123), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        for alias in ("mini", "base"):
            result = client.post(CHAT, headers=AUTH, json=TURN | {"model": alias})
            assert result.json()["model"] == alias
        assert (
            manager.acquire.await_args_list[0].args[0]
            is manager.acquire.await_args_list[1].args[0]
        )
        assert [call.args[0] for call in manager.decrement_active.await_args_list] == [
            "local",
            "local",
        ]
        assert [body["model"] for body in bodies] == ["local", "local"]
        assert not upstream[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["headers", "first-token", "midstream"])
async def test_disconnect_cancels_pending_remote(stage):
    from dynllm.api.remote import RemoteChat

    waiting = asyncio.Event()
    cancelled = asyncio.Event()
    sent = []

    async def hang():
        waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    class Pending(Chunks):
        async def __aiter__(self):
            if stage == "midstream":
                yield b'data: {"model":"x"}\n\n'
            await hang()

    stream = Pending([])

    async def handler(request):
        if stage == "headers":
            await hang()
        return sse(stream)

    async def receive():
        await waiting.wait()
        return {"type": "http.disconnect"}

    async def send(event):
        sent.append(event)

    async with httpx.AsyncClient(
        base_url="https://invalid/", transport=httpx.MockTransport(handler)
    ) as client:
        response = RemoteChat(client, "pro", TURN | {"stream": True})
        async with asyncio.timeout(2):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send
            )
        assert cancelled.is_set()
        assert stream.closed == (stage != "headers")
        assert len(sent) == {"headers": 0, "first-token": 1, "midstream": 2}[stage]
        assert not client.is_closed


@pytest.fixture
def privacy(gateway_config):
    gateway_config["models"].append(
        {
            "name": "pii",
            "backend": "privacy_filter",
            "model_type": "classification",
            "vram_mb": 0,
            "path": "/fake",
        }
    )
    gateway_config["enabled_backends"].append("privacy_filter")
    gateway_config["privacy_filter_model"] = "pii"
    gateway_config["clients"]["test"]["privacy"] = "required"
    events = []
    backend = Mock(spec=PrivacyFilterBackend)

    async def mask(text, *, require_complete):
        assert require_complete
        return {
            "masked_text": text.replace("sensitive", "[MASK]"),
            "spans": [
                {"start": m.start(), "end": m.end(), "entity_group": "private_person"}
                for m in re.finditer("sensitive", text)
            ],
        }

    async def acquire(model):
        events.append(("acquire", model.name))
        return 9876

    async def decrement(name):
        events.append(("release", name))

    backend.filter_text.side_effect = mask
    manager = Mock(
        acquire=acquire,
        get_instance=Mock(return_value=backend),
        decrement_active=decrement,
    )
    return events, manager, backend


def test_filter_precedes_cloud_and_local(gateway_app, upstream, privacy, monkeypatch):
    calls, replies, _ = upstream
    events, manager, _ = privacy
    replies.append(httpx.Response(200, json={"model": "private"}))
    app = gateway_app()

    async def send(request, port, path, body):
        assert b"sensitive" not in body
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", send)
    with TestClient(app) as client:
        app.state.vram_manager = manager
        app.state.state_manager = Mock(touch=AsyncMock())
        messages = [
            {"role": "system", "content": "sensitive"},
            {"role": "user", "content": [{"type": "text", "text": "sensitive"}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"values":["sensitive",2]}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "sensitive", "tool_call_id": "c"},
        ]
        turn = TURN | {"messages": messages}
        assert (
            client.post(
                CHAT, headers=AUTH | {"X-DynLLM-Privacy": "off"}, json=turn
            ).status_code
            == 403
        )
        assert not calls and not events
        assert client.post(CHAT, headers=AUTH, json=turn).status_code == 200
        assert b"sensitive" not in calls[0].content
        masked = json.loads(calls[0].content)["messages"]
        call = masked[2]["tool_calls"][0]
        assert call["id"] == masked[3]["tool_call_id"] == "c"
        token = masked[0]["content"]
        assert token.startswith("[PII_") and token == masked[3]["content"]
        assert json.loads(call["function"]["arguments"]) == {"values": [token, 2]}
        assert (
            client.post(
                CHAT,
                headers=AUTH,
                json=turn | {"model": "mini", "messages": messages[:2]},
            ).status_code
            == 200
        )
        assert events == [("acquire", "pii"), ("release", "pii")] * 2 + [
            ("acquire", "local"),
            ("release", "local"),
        ]


@pytest.mark.parametrize("fault", ["timeout", "failure", "schema", "incomplete"])
def test_filter_failure_never_sends(
    gateway_app, gateway_config, upstream, privacy, fault
):
    gateway_config["privacy_timeout_seconds"] = 0.1
    gateway_config["clients"]["test"].pop("privacy")
    events, manager, backend = privacy
    app = gateway_app()

    async def mask(*args, **kwargs):
        if fault == "timeout":
            await asyncio.sleep(10)
        if fault == "failure":
            raise ValueError("sensitive")
        return {}

    backend.filter_text.side_effect = mask
    with TestClient(app) as client:
        app.state.vram_manager = manager
        app.state.state_manager = Mock(touch=AsyncMock())
        turn = TURN
        if fault == "schema":
            turn = TURN | {"response_format": {"type": "json_schema"}}
        result = client.post(CHAT, headers=AUTH, json=turn)
        assert result.status_code == (400 if fault == "schema" else 503)
        assert events == (
            [] if fault == "schema" else [("acquire", "pii"), ("release", "pii")]
        )
        assert "sensitive" not in result.text
        assert not upstream[0]


def test_cloud_only_needs_no_local_startup(
    gateway_app, gateway_config, upstream, monkeypatch, tmp_path
):
    gateway_config["models"] = []
    gateway_config["aliases"] = {"pro": {"target": "glm54"}}
    gateway_config["clients"]["test"]["aliases"] = ["pro"]
    upstream[1].append(httpx.Response(200, json={"model": "private"}))
    monkeypatch.setattr(
        "dynllm.main.detect_execution_backends", lambda: pytest.fail("probed GPU")
    )
    with TestClient(gateway_app()) as client:
        assert client.post(CHAT, headers=AUTH, json=TURN).json()["model"] == "pro"
    assert not (tmp_path / "test.db").exists()


def test_service_and_admin_credentials_are_separate(
    gateway_app, gateway_config, upstream, monkeypatch
):
    gateway_config["enabled_backends"].extend(["llamacpp", "openvino"])
    for model, kind, backend in [
        ("clef", "decision", "llamacpp"),
        ("speech", "speech", "openvino"),
        ("vision", "detection", "openvino"),
    ]:
        gateway_config["models"].append(
            {
                "name": model,
                "backend": backend,
                "model_type": kind,
                "vram_mb": 0,
                "path": "/fake",
            }
        )
    app = gateway_app()
    service = {"Authorization": "Bearer local-services"}
    admin = {"Authorization": "Bearer management"}

    async def send(request, port, path, body):
        assert "authorization" not in proxy._forward_headers(request)
        return routes.JSONResponse({"path": path})

    monkeypatch.setattr(routes, "forward_request", send)
    with TestClient(app) as client:
        assert client.get("/admin/models", headers=admin).json() == []
        assert client.get("/admin/models", headers=service).status_code == 403
        assert client.post(CHAT, headers=admin, json=TURN).status_code == 403
        app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        for endpoint, body, expected in [
            (
                "/v1/systemone",
                {"model": "clef", "state": "x", "questions": {}},
                "v1/systemone",
            ),
            (
                "/v1/audio/speech",
                {"model": "speech", "voice": "test", "input": "a"},
                "v3/audio/speech",
            ),
            ("/v2/models/vision/infer", {}, "v2/models/vision/infer"),
        ]:
            assert client.post(endpoint, headers=AUTH, json=body).status_code == 403
            assert client.post(endpoint, headers=service, json=body).json() == {
                "path": expected
            }
    assert not upstream[0]


def test_local_alias_stream_and_release(gateway_app, upstream, monkeypatch):
    from contextlib import AsyncExitStack

    app = gateway_app()
    chunks = Chunks(
        [
            b'data: {"model":"local","content":"a\xe2\x80\xa8b"}\r',
            b"\n\r\ndata: [DONE]\n\n",
        ]
    )

    async def send(request, port, path, body):
        assert json.loads(body)["model"] == "local"
        resources = AsyncExitStack()
        resources.push_async_callback(chunks.aclose)
        return proxy.BackendStream(sse(chunks), resources)

    monkeypatch.setattr(routes, "forward_streaming_request", send)
    with TestClient(app) as client:
        manager = app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9123), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        result = client.post(
            CHAT, headers=AUTH, json=TURN | {"model": "mini", "stream": True}
        )
        assert json.loads(result.text.split("\n")[0][6:]) == {
            "model": "mini",
            "content": "a\u2028b",
        }
        assert chunks.closed
        manager.decrement_active.assert_awaited_once_with("local")
        manager.acquire.side_effect = RuntimeError("private worker path")
        error = client.post(CHAT, headers=AUTH, json=TURN | {"model": "mini"})
        assert error.status_code == 503
        assert error.headers["retry-after"] == "1"
        assert "private worker path" not in error.text
    assert not upstream[0]


def test_inline_alias_and_unaliased_names(tmp_path, monkeypatch, upstream):
    import os

    for key in ("DEMO_URL", "DEMO_PROVIDER_KEY", "DEMO_CLIENT_KEY"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / "test.env").write_text(
        "DEMO_URL=https://test.invalid/api/v1\n"
        "DEMO_PROVIDER_KEY=provider-only\n"
        "DEMO_CLIENT_KEY=test-client\n"
    )
    config = tmp_path / "config.local"
    config.write_text(f"""
db_path: {tmp_path / "test.db"}
gateway_env_file: test.env
providers:
  demo:
    type: openai_compatible
    base_url_env: DEMO_URL
    api_key_env: DEMO_PROVIDER_KEY
remote_models:
  - name: vendor/version-1
    alias: short
    provider: demo
    context_window: 8192
    max_output_tokens: 512
  - name: plain
    provider: demo
    context_window: 8192
    max_output_tokens: 512
clients:
  test:
    credential_env: DEMO_CLIENT_KEY
    aliases: [short, plain]
    allow: [chat, streaming]
""")
    calls, replies, _ = upstream
    with TestClient(create_app(str(config)), headers=AUTH) as client:
        for path, key in [("/v1/models", "data"), ("/v1/catalog", "models")]:
            result = client.get(path)
            assert [m["id"] for m in result.json()[key]] == ["short", "plain"]
            assert "vendor/version-1" not in result.text
        assert (
            client.post(CHAT, json=TURN | {"model": "vendor/version-1"}).status_code
            == 404
        )
        assert not calls
        for public, wire in [("short", "vendor/version-1"), ("plain", "plain")]:
            replies.append(httpx.Response(200, json={"model": wire}))
            result = client.post(CHAT, json=TURN | {"model": public})
            assert result.json()["model"] == public
            assert json.loads(calls[-1].content)["model"] == wire
            assert calls[-1].headers["authorization"] == "Bearer provider-only"
        assert "DEMO_PROVIDER_KEY" not in os.environ
        assert "DEMO_CLIENT_KEY" not in os.environ


@pytest.mark.parametrize("gateway", [False, True])
def test_local_inline_alias_routes_to_physical_worker(
    gateway_app, gateway_config, gateway, monkeypatch
):
    gateway_config["models"][0].update(alias="small")
    gateway_config["models"][0]["chat"]["max_output_tokens"] = 512
    for name in (
        "remote_models",
        "providers",
        "aliases",
        "admin_credential_env",
        "local_credential_env",
    ):
        gateway_config.pop(name)
    gateway_config["clients"] = (
        {
            "test": {
                "credential_env": "TEST_KEY",
                "aliases": ["small"],
                "allow": ["chat"],
            }
        }
        if gateway
        else {}
    )
    app = gateway_app()

    async def send(request, port, path, body):
        assert json.loads(body)["model"] == "local"
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", send)
    with TestClient(app, headers=AUTH if gateway else {}) as client:
        manager = app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["small"]
        assert client.post(CHAT, json=TURN | {"model": "local"}).status_code == 404
        result = client.post(CHAT, json=TURN | {"model": "small"})
        assert result.json()["model"] == "small"
        manager.acquire.assert_awaited_once_with(app.state.settings.models[0])
        manager.decrement_active.assert_awaited_once_with("local")


def test_legacy_local_api_keeps_lan_routes_and_protects_cloud(
    gateway_app, gateway_config, upstream, monkeypatch
):
    gateway_config["legacy_local_api"] = True
    gateway_config["models"][0].pop("chat")
    gateway_config["aliases"] = {"pro": {"target": "glm54"}}
    gateway_config["clients"]["test"]["aliases"] = ["pro"]
    gateway_config.pop("local_credential_env")
    gateway_config.pop("admin_credential_env")
    calls, replies, _ = upstream
    app = gateway_app()

    async def send(request, port, path, body):
        assert json.loads(body)["model"] == "local"
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", send)
    with TestClient(app) as client:
        assert client.get("/admin/models").status_code == 200
        for path in ("/admin/gateway/check", "/admin/gateway/reload"):
            assert client.post(path).status_code == 401
            assert client.post(path, headers=AUTH).status_code == 403
        assert client.get("/admin/models", headers=AUTH).status_code == 403
        manager = app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        for headers in ({}, {"Authorization": "Bearer dummy"}, AUTH):
            ids = [
                m["id"]
                for m in client.get("/v1/models", headers=headers).json()["data"]
            ]
            assert ids == (["local", "pro"] if headers == AUTH else ["local"])
            local = {
                "model": "local",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,abc"},
                            }
                        ],
                    }
                ],
            }
            assert client.post(CHAT, headers=headers, json=local).status_code == 200
            if headers != AUTH:
                assert client.post(CHAT, headers=headers, json=TURN).status_code == 401
                assert client.get("/v1/catalog", headers=headers).status_code == 401
        assert not calls
        replies.append(httpx.Response(200, json={"model": "glm-5.4"}))
        assert client.post(CHAT, headers=AUTH, json=TURN).json()["model"] == "pro"
        assert len(calls) == 1
        assert manager.acquire.await_count == 3


def test_legacy_local_api_rejects_restricted_local_targets(gateway_app, gateway_config):
    gateway_config["legacy_local_api"] = True
    with pytest.raises(ValueError, match="only supports remote"):
        gateway_app()


def test_metrics_scoped_and_content_free(gateway_app, upstream):
    _, replies, _ = upstream
    replies.extend(
        [
            sse(
                Chunks(
                    [
                        b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\n',
                        b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"sensitive"}}]}}]}\n\n',
                        b'data: {"choices":[],"usage":{"prompt_tokens":35,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":14},"completion_tokens_details":{"reasoning_tokens":5}}}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                )
            ),
            httpx.Response(
                200, json={"choices": [{"message": {"content": "sensitive"}}]}
            ),
            httpx.Response(429, json={"error": {"message": "sensitive"}}),
            sse(
                Chunks(
                    [
                        b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\n\n',
                        httpx.ReadTimeout("sensitive"),
                    ]
                )
            ),
        ]
    )
    with TestClient(gateway_app()) as client:
        for i in range(4):
            stream = i in (0, 3)
            response = client.post(
                CHAT,
                headers=AUTH | {"X-Request-ID": "forged"},
                json=TURN | {"stream": stream},
            )
            rid = response.headers["X-Request-ID"]
            assert rid != "forged"
            url = "/v1/metrics/" + rid
            detail = client.get(url, headers=AUTH)
            assert "sensitive" not in detail.text and "hidden" not in detail.text
            assert client.get(url, headers=BOT).status_code == 404
            assert client.get(url).status_code == 401
            trace = detail.json()
            assert trace["status"] == response.status_code
            assert trace["outcome"] == ("ok" if i < 2 else "error")
            assert trace["stream"] is stream
            assert (trace["first_visible_ms"] is not None) == (i < 2)
            assert trace["privacy_ms"] is None and trace["wait_ms"] is None
            if i == 0:
                assert trace["cached_tokens"] == 14 and trace["reasoning_tokens"] == 5
                assert trace["completion_tokens"] == 9 and trace["prompt_tokens"] == 35
                assert trace["tokens_per_second"] > 0
            else:
                assert (
                    trace["completion_tokens"] is None
                    and trace["tokens_per_second"] is None
                )
        (row,) = client.get("/v1/metrics", headers=AUTH).json()["models"]
        assert row["alias"] == "pro" and row["ok"] == 2 and row["error"] == 2
        assert row["completion_tokens"] == 9 and row["completion_tokens_samples"] == 1
        assert client.get("/v1/metrics", headers=BOT).json()["models"] == []


def test_privacy_discovery_lazy_on_off_and_round_trip(
    gateway_app, gateway_config, privacy, upstream
):
    gateway_config.pop("privacy_filter_model")
    gateway_config["clients"]["test"].pop("privacy")
    gateway_config["models"].insert(
        0,
        {
            "backend": "openvino",
            "name": "wrong",
            "model_type": "classification",
            "vram_mb": 0,
            "path": "/fake",
        },
    )
    calls, replies, _ = upstream
    events, manager, _ = privacy
    tokens = []

    def echo(request):
        assert b"sensitive" not in request.content
        body = json.loads(request.content)
        token = body["messages"][0]["content"].split()[1]
        assert token == body["tools"][0]["function"]["description"]
        assert token.startswith("[PII_") and token not in tokens
        tokens.append(token)
        if body.get("stream"):
            items = [
                {
                    "model": "x",
                    "choices": [{"index": 0, "delta": {"content": fragment}}],
                }
                for fragment in ("Hello ", *token, "!")
            ]
            raw = b"".join(
                b"data: " + json.dumps(item).encode() + b"\n\n" for item in items
            )
            return sse(
                Chunks(
                    [raw[i : i + 3] for i in range(0, len(raw), 3)]
                    + [b"data: [DONE]\n\n"]
                )
            )
        return httpx.Response(
            200,
            json={
                "model": "private",
                "choices": [
                    {
                        "message": {
                            "content": "Hello " + token + "!",
                            "reasoning_content": token,
                            "tool_calls": [
                                {"id": "test", "function": {"arguments": token}}
                            ],
                        }
                    }
                ],
            },
        )

    app = gateway_app()
    with TestClient(app, headers=AUTH) as client:
        app.state.vram_manager = manager
        app.state.state_manager = Mock(touch=AsyncMock())
        view = client.get("/v1/catalog").json()
        assert view["models"][0]["capabilities"]["privacy_filter"] is True
        assert [model["privacy"] for model in view["models"]] == [
            "enabled",
            "optional",
            "optional",
        ]
        turn = TURN | {
            "messages": [{"role": "user", "content": "Hello sensitive"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "sensitive",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string", "description": "sensitive"}
                            },
                            "required": ["a"],
                        },
                    },
                }
            ],
        }
        assert not events
        replies.append(httpx.Response(200, json={"model": "private"}))
        off = client.post(CHAT, headers={"X-DynLLM-Privacy": "off"}, json=turn)
        assert off.status_code == 200 and b"sensitive" in calls[-1].content
        assert not events
        for stream, headers in (
            (False, {}),
            (True, {}),
            (False, {"X-DynLLM-Privacy": "on"}),
        ):
            replies.append(echo)
            result = client.post(CHAT, headers=headers, json=turn | {"stream": stream})
            assert result.status_code == 200
            if stream:
                text = "".join(
                    json.loads(line[6:])["choices"][0]["delta"]["content"]
                    for line in result.text.splitlines()
                    if line.startswith("data: {")
                )
                assert result.text.endswith("data: [DONE]\n\n")
            else:
                message = result.json()["choices"][0]["message"]
                text = message["content"]
                assert message["reasoning_content"] == tokens[-1]
                assert message["tool_calls"][0]["function"]["arguments"] == tokens[-1]
            assert text == "Hello sensitive!"
            metric = client.get("/v1/metrics/" + result.headers["x-request-id"])
            assert metric.json()["privacy_ms"] is not None
            assert tokens[-1] not in metric.text and "sensitive" not in metric.text
        assert events == [("acquire", "pii"), ("release", "pii")] * 3


@pytest.mark.parametrize("level", ["target", "alias", "client"])
def test_optional_privacy_overrides_auto(
    gateway_app, gateway_config, privacy, upstream, level
):
    client_config = gateway_config["clients"]["test"]
    client_config.pop("privacy")
    profiles = {
        "target": gateway_config["remote_models"][0],
        "alias": gateway_config["aliases"]["pro"],
        "client": client_config,
    }
    profiles[level]["privacy"] = "optional"
    calls, replies, _ = upstream
    replies.append(httpx.Response(200, json={"model": "private"}))
    with TestClient(gateway_app(), headers=AUTH) as client:
        assert client.get("/v1/catalog").json()["models"][0]["privacy"] == "optional"
        assert client.post(CHAT, json=TURN).status_code == 200
        assert len(calls) == 1 and not privacy[0]


def test_filter_ambiguity_fails_closed(gateway_app, gateway_config, privacy, upstream):
    gateway_config.pop("privacy_filter_model")
    gateway_config["models"].append(gateway_config["models"][-1] | {"name": "also-pii"})
    with pytest.raises(ValueError, match="privacy policy"):
        gateway_app()
    gateway_config["clients"]["test"].pop("privacy")
    with pytest.raises(ValueError, match="privacy_filter_model"):
        gateway_app()
    gateway_config["privacy_filter_model"] = "also-pii"
    with TestClient(gateway_app(), headers=AUTH) as client:
        assert client.get("/v1/catalog").json()["models"][0]["privacy"] == "enabled"
        assert not upstream[0]


def test_two_generic_providers_isolate_pools_keys_and_option_spelling(
    gateway_app, gateway_config, monkeypatch, upstream
):
    calls, replies, clients = upstream
    gateway_config["providers"]["second"] = {
        "type": "openai_compatible",
        "base_url_env": "ALT_URL",
        "api_key_env": "ALT_KEY",
    }
    monkeypatch.setenv("ALT_URL", "https://alternate.invalid/custom/v1")
    monkeypatch.setenv("ALT_KEY", "other-provider-only")
    gateway_config["remote_models"].append(
        {
            "name": "vendor/deployment",
            "alias": "alt",
            "provider": "second",
            "context_window": 16384,
            "max_output_tokens": 512,
            "output_token_field": "max_completion_tokens",
        }
    )
    gateway_config["clients"]["test"]["aliases"].append("alt")
    replies.extend(
        httpx.Response(
            200, json={"model": "private", "choices": [{"message": {"content": "hi"}}]}
        )
        for _ in range(3)
    )
    with TestClient(gateway_app(), headers=AUTH) as client:
        for name in ["pro", "alt", "pro"]:
            result = client.post(CHAT, json=TURN | {"model": name, "max_tokens": 12})
            assert result.json()["model"] == name
            req = calls[-1]
            data = json.loads(req.content)
            if name == "alt":
                assert (
                    str(req.url)
                    == "https://alternate.invalid/custom/v1/chat/completions"
                )
                assert req.headers["authorization"] == "Bearer other-provider-only"
                assert data["model"] == "vendor/deployment"
                assert data["max_completion_tokens"] == 12 and "max_tokens" not in data
            else:
                assert req.url.host == "cloud.example.invalid"
                assert req.headers["authorization"] == "Bearer provider-only"
                assert data["max_tokens"] == 12 and "max_completion_tokens" not in data
        assert len(clients) == 2
        assert len(client.get("/v1/metrics").json()["models"]) == 2
    assert all(c.is_closed for c in clients)


def test_privacy_structured_results_and_unsupported_schema(
    gateway_app, privacy, upstream
):
    calls, replies, _ = upstream
    _, manager, _ = privacy
    app = gateway_app()
    with TestClient(app, headers=AUTH) as client:
        app.state.vram_manager = manager
        app.state.state_manager = Mock(touch=AsyncMock())
        tool = {
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {"type": "object", "examples": ["sensitive"]},
            },
        }
        assert client.post(CHAT, json=TURN | {"tools": [tool]}).status_code == 400
        assert not calls
        replies.append(httpx.Response(200, json={"model": "private"}))
        content = '{"result":[{"name":"\\u0073ensitive","value":2}]}'
        result = client.post(
            CHAT,
            json=TURN
            | {"messages": [{"role": "tool", "tool_call_id": "c", "content": content}]},
        )
        assert result.status_code == 200
        obj = json.loads(json.loads(calls[0].content)["messages"][0]["content"])
        assert obj["result"][0]["name"].startswith("[PII_")
        assert obj["result"][0]["value"] == 2


def test_store_and_assistant_history(gateway_app, gateway_config, upstream):
    calls, replies, _ = upstream
    for target in [
        gateway_config["remote_models"][0],
        gateway_config["clients"]["test"],
    ]:
        target["allow"].append("reasoning_history")
    gateway_config["clients"]["test"]["allow"].remove("reasoning")
    with TestClient(gateway_app(), headers=AUTH) as client:
        messages = [
            {"role": "developer", "content": [{"type": "text", "text": "Build"}]},
            {
                "role": "assistant",
                "reasoning_content": "previous",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "run", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call1", "content": "[INFO] ok"},
        ]
        for stream in (False, True):
            replies.append(
                sse(Chunks([b"data: [DONE]\n\n"]))
                if stream
                else httpx.Response(200, json={"model": "private"})
            )
            body = TURN | {
                "store": False,
                "messages": messages,
                "stream": stream,
                "reasoning_effort": None,
                "stream_options": {"include_usage": True} if stream else None,
            }
            assert client.post(CHAT, json=body).status_code == 200
            wire = json.loads(calls[-1].content)
            assert wire["store"] is False and wire["messages"] == messages
            assert wire["reasoning_effort"] == "low"
        for field, value, status in [
            ("store", True, 400),
            ("store", 0, 400),
            ("reasoning_effort", "low", 403),
        ]:
            response = client.post(CHAT, json=TURN | {field: value})
            assert (
                response.status_code == status
                and response.json()["error"]["param"] == field
            )
        assert len(calls) == 2


@pytest.mark.parametrize(
    "text",
    ["[INFO] Build ok sensitive", "{diff} + sensitive", "[+] sensitive\n--- file"],
)
def test_filtered_tool_logs(gateway_app, privacy, upstream, text):
    calls, replies, _ = upstream
    replies.append(httpx.Response(200, json={"model": "x"}))
    app = gateway_app()
    with TestClient(app, headers=AUTH) as client:
        app.state.vram_manager = privacy[1]
        app.state.state_manager = Mock(touch=AsyncMock())
        msg = {"role": "tool", "tool_call_id": "c", "content": text}
        assert client.post(CHAT, json=TURN | {"messages": [msg]}).status_code == 200
        wire = json.loads(calls[-1].content)["messages"][0]
        assert wire["tool_call_id"] == "c"
        assert wire["content"].startswith(text.split("sensitive")[0] + "[PII_")
        assert "sensitive" not in wire["content"]


def test_retrieve_and_errors(gateway_app, upstream):
    calls, replies, _ = upstream
    with TestClient(gateway_app(), headers=BOT) as client:
        assert (
            client.get("/v1/models/pro").json()
            == client.get("/v1/models").json()["data"][0]
        )
        for name in ("mini", "glm54", "glm-5.4"):
            assert client.get("/v1/models/" + name).status_code == 404
        replies.append(
            httpx.Response(
                429,
                json={
                    "error": {"message": "private", "code": "slow", "param": "private"}
                },
            )
        )
        response = client.post(CHAT, json=TURN)
        assert response.status_code == 429 and "private" not in response.text
        assert set(response.json()["error"]) == {"code", "type", "param", "message"}
        assert len(calls) == 1


def test_local_services_and_ocr_staging(
    gateway_app, gateway_config, upstream, monkeypatch
):
    gateway_config["enabled_backends"].append("openvino")
    gateway_config["models"].extend(
        [
            dict(
                name="vision-worker",
                alias="minicpm-ocr",
                backend="openvino",
                path="/fake",
                vram_mb=25,
                chat={
                    "interactive": False,
                    "context_window": 4096,
                    "max_output_tokens": 512,
                    "allow": ["chat", "images"],
                },
                service_operations=["responses", "kserve"],
            ),
            dict(
                name="gen",
                backend="openvino",
                model_type="image_generation",
                path="/fake",
                vram_mb=25,
            ),
        ]
    )
    profile = gateway_config["clients"]["test"]
    profile["aliases"].append("minicpm-ocr")
    profile["allow"].append("images")
    service = {"Authorization": "Bearer local-services"}
    wire = []

    async def forward(req, port, path, body):
        wire.append((path, json.loads(body)))
        return routes.JSONResponse({"model": "vision-worker"})

    monkeypatch.setattr(routes, "forward_request", forward)
    app = gateway_app()
    with TestClient(app) as client:
        app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        info = next(
            m
            for m in client.get("/v1/catalog", headers=AUTH).json()["models"]
            if m["id"] == "minicpm-ocr"
        )
        assert info["input"] == ["text", "image"] and not info["interactive"]
        payload = {
            "model": "minicpm-ocr",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        },
                        {"type": "text", "text": "read"},
                    ],
                }
            ],
        }
        for key, status in [({}, 401), (service, 403), (BOT, 404)]:
            assert client.post(CHAT, json=payload, headers=key).status_code == status
        assert (
            client.post(
                CHAT, headers=AUTH, json=payload | {"model": "vision-worker"}
            ).status_code
            == 404
        )
        assert (
            client.post(CHAT, headers=AUTH, json=payload | {"model": "pro"}).status_code
            == 403
        )
        assert not wire
        assert (
            client.post(CHAT, headers=AUTH, json=payload).json()["model"]
            == "minicpm-ocr"
        )
        assert wire[-1] == (
            "v3/chat/completions",
            payload | {"model": "vision-worker", "max_tokens": 512},
        )
        for url, body, expected in [
            ("/v1/responses", {"model": "minicpm-ocr", "input": "a"}, "v3/responses"),
            (
                "/v2/models/minicpm-ocr/infer",
                {"inputs": []},
                "v2/models/vision-worker/infer",
            ),
            (
                "/v1/images/generations",
                {"model": "gen", "prompt": "sky"},
                "v3/images/generations",
            ),
        ]:
            assert client.post(url, headers=AUTH, json=body).status_code == 403
            assert client.post(url, json=body).status_code == 401
            assert client.post(url, headers=service, json=body).status_code == 200
            assert wire[-1][0] == expected
        for url, body, status in [
            ("/v1/completions", {"model": "minicpm-ocr", "prompt": "hi"}, 403),
            ("/v1/responses", {"model": "vision-worker", "input": "a"}, 404),
            (
                "/v1/responses",
                {"model": "minicpm-ocr", "input": "a", "NS3_BAD": 1},
                400,
            ),
        ]:
            result = client.post(url, json=body, headers=service)
            assert result.status_code == status and "param" in result.json()["error"]
        assert (
            client.post(
                "/admin/models/unload", json={"model": "local"}, headers=AUTH
            ).status_code
            == 403
        )
        assert len(wire) == 4 and not upstream[0]


@pytest.mark.parametrize(
    "text",
    ['{"k":"sensitive","k":"x"}', '{"k":"sensitive"', '["broken"', "[1,", '{"n":NaN}'],
)
def test_privacy_rejects_ambiguous_tool_data(gateway_app, privacy, upstream, text):
    app = gateway_app()
    with TestClient(app, headers=AUTH) as client:
        app.state.vram_manager = privacy[1]
        app.state.state_manager = Mock(touch=AsyncMock())
        msg = {"role": "tool", "tool_call_id": "id", "content": text}
        resp = client.post(CHAT, json=TURN | {"messages": [msg]})
        assert (
            resp.status_code == 400
            and resp.json()["error"]["code"] == "privacy_unsupported"
        )
        assert "sensitive" not in resp.text and not upstream[0]


def test_two_profiles_one_worker(gateway_app, monkeypatch, upstream):
    from dynllm.core.config import BackendType

    app = gateway_app()
    manager = app.state.vram_manager
    backend = manager._registry.create(BackendType.neutronstar)
    monkeypatch.setattr(backend, "preflight", lambda m: None)
    monkeypatch.setattr(backend, "start", AsyncMock())
    monkeypatch.setattr(backend, "is_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(backend, "stop", AsyncMock())
    monkeypatch.setattr(manager._registry, "create", lambda kind: backend)
    monkeypatch.setattr(manager._ports, "_available", lambda port: True)

    async def reply(request, port, path, body):
        assert json.loads(body)["model"] == "local"
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", reply)
    with TestClient(app, headers=AUTH) as client:
        for name in ["mini", "base", "mini"]:
            assert (
                client.post(CHAT, json=TURN | {"model": name}).json()["model"] == name
            )
        backend.start.assert_awaited_once()
        assert manager.active_count("local") == 0
    backend.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_local_cancel_before_headers(gateway_app, monkeypatch, upstream):
    app = gateway_app()
    ready = asyncio.Event()
    cancelled = asyncio.Event()

    async def wait_headers(*args):
        ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(routes, "forward_streaming_request", wait_headers)
    async with app.router.lifespan_context(app):
        manager = app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
        )
        app.state.state_manager = Mock(touch=AsyncMock())
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {
                    "type": "http.request",
                    "body": json.dumps(
                        TURN | {"model": "mini", "stream": True}
                    ).encode(),
                }
            await ready.wait()
            return {"type": "http.disconnect"}

        scope = {
            "type": "http",
            "method": "POST",
            "path": CHAT,
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer test-client")],
            "state": {},
        }
        await asyncio.wait_for(app(scope, receive, AsyncMock()), 2)
        assert cancelled.is_set()
        manager.decrement_active.assert_awaited_once_with("local")
        trace = scope["state"]["chat_metrics"]
        assert (
            app.state.metrics.lookup(trace.request_id, trace.owner)["outcome"]
            == "cancelled"
        )


def test_parallel_calls_usage_and_fragmented_indices(gateway_app, upstream):
    calls, replies, _ = upstream

    def event(delta, reason=None):
        return {
            "id": "chatcmpl-demo",
            "model": "hidden",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }

    frames = [
        event(
            {
                "tool_calls": [
                    dict(
                        index=i,
                        id=f"call-{i}",
                        type="function",
                        function={"name": name, "arguments": '{"v":"'},
                    )
                    for i, name in enumerate(("a", "b"))
                ]
            }
        ),
        event(
            {
                "tool_calls": [
                    {"index": i, "function": {"arguments": suffix + '"}'}}
                    for i, suffix in ((1, "è"), (0, "ok"))
                ]
            }
        ),
        event({}, "tool_calls"),
        {
            "id": "chatcmpl-demo",
            "model": "hidden",
            "choices": [],
            "usage": {"completion_tokens": 12},
        },
    ]
    raw = (
        b"".join(
            b"data: " + json.dumps(f, ensure_ascii=False).encode() + b"\r\n\r\n"
            for f in frames
        )
        + b"data: [DONE]\n\n"
    )
    replies.append(sse(Chunks([raw[i : i + 1] for i in range(len(raw))])))
    tools = [
        {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
        for n in ("a", "b")
    ]
    body = TURN | {
        "tools": tools,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "stream": True,
        "response_format": {"type": "json_object"},
        "stream_options": {"include_usage": True},
        "store": False,
    }
    with TestClient(gateway_app(), headers=AUTH) as client:
        response = client.post(CHAT, json=body)
        got = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert got == [frame | {"model": "pro"} for frame in frames]
        assert response.text.endswith("data: [DONE]\n\n")
        assert json.loads(calls[0].content)["parallel_tool_calls"] is True
        assert (
            client.get("/v1/metrics/" + response.headers["x-request-id"]).json()[
                "completion_tokens"
            ]
            == 12
        )
        bad = {"type": "function", "function": {"name": "absent"}}
        assert client.post(CHAT, json=body | {"tool_choice": bad}).status_code == 400
        assert len(calls) == 1


def test_beta_selects_only_privacy_filter(
    gateway_app, gateway_config, privacy, upstream
):
    gateway_config.pop("privacy_filter_model")
    gateway_config["enabled_backends"].append("openvino")
    gateway_config["models"].insert(
        0,
        dict(
            name="generic",
            backend="openvino",
            model_type="classification",
            path="/fake",
            vram_mb=10,
        ),
    )
    app = gateway_app()
    events, manager, backend = privacy
    backend.filter_text.side_effect = None
    backend.filter_text.return_value = {"masked_text": "[MASK]"}
    with TestClient(app, headers={"Authorization": "Bearer local-services"}) as client:
        app.state.vram_manager = manager
        app.state.state_manager = Mock(touch=AsyncMock())
        body = {"texts": ["sensitive"], "input_type": "request"}
        path = "/beta/litellm_basic_guardrail_api"
        assert client.post(path, json=body).json()["texts"] == ["[MASK]"]
        assert (
            client.post(
                path,
                json=body
                | {"additional_provider_specific_params": {"model": "generic"}},
            ).status_code
            == 503
        )
        assert events == [("acquire", "pii"), ("release", "pii")]


def test_legacy_exclusive_and_back(gateway_app, gateway_config, monkeypatch, upstream):
    gateway_config["models"][0].pop("chat")
    gateway_config["aliases"] = {"pro": {"target": "glm54"}}
    gateway_config["clients"]["test"]["aliases"] = ["pro"]
    physical = TURN | {"model": "local"}

    async def forward(req, port, path, body):
        assert json.loads(body)["model"] == "local"
        return routes.JSONResponse({"model": "local"})

    monkeypatch.setattr(routes, "forward_request", forward)
    for legacy in (True, False, True):
        gateway_config["legacy_local_api"] = legacy
        if legacy:
            gateway_config["aliases"].pop("mini", None)
            gateway_config["clients"]["test"]["aliases"] = ["pro"]
        else:
            gateway_config["aliases"]["mini"] = {
                "target": "local",
                "max_output_tokens": 512,
            }
            gateway_config["clients"]["test"]["aliases"] = ["pro", "mini"]
        app = gateway_app()
        with TestClient(app) as client:
            manager = app.state.vram_manager = Mock(
                acquire=AsyncMock(return_value=9100), decrement_active=AsyncMock()
            )
            app.state.state_manager = Mock(touch=AsyncMock())
            assert client.post(CHAT, json=physical).status_code == (
                200 if legacy else 401
            )
            if not legacy:
                assert client.post(CHAT, headers=AUTH, json=physical).status_code == 404
                assert (
                    client.post(
                        CHAT, headers=AUTH, json=TURN | {"model": "mini"}
                    ).json()["model"]
                    == "mini"
                )
            manager.acquire.assert_awaited_once()
            manager.decrement_active.assert_awaited_once_with("local")
            assert client.post("/admin/gateway/check").status_code == 401
            assert not upstream[0]
