"""Loopback acceptance. Only synthetic requests, no real provider or user profile."""

import asyncio
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import uvicorn
import yaml
from fastapi.responses import JSONResponse

from dynllm.api import routes
from dynllm.api.proxy import BackendStream
from dynllm.api.remote import Provider
from dynllm.core.config import load_config

KEY = "test-client"
AUTH = {"Authorization": f"Bearer {KEY}"}
TEXT = "[INFO] Build ok alice.smoke@example.org"
TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}
CALL = {
    "id": "call_one",
    "type": "function",
    "function": {"name": "read", "arguments": '{"path":"log.txt"}'},
}
HISTORY = [
    {"role": "user", "content": "Check the build"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [CALL],
        "reasoning_content": "checking",
    },
    {"role": "tool", "tool_call_id": "call_one", "content": TEXT},
]


@pytest.fixture
def loopback(gateway_config, gateway_app, monkeypatch, tmp_path, request):
    mode = getattr(request, "param", False)
    real = mode is True
    if mode == "services":
        gateway_config["enabled_backends"].append("openvino")
        gateway_config["models"].extend(
            dict(
                name=kind,
                backend="openvino",
                path="/fixture",
                model_type=kind,
                vram_mb=10,
                **(
                    {
                        "alias": "service-llm",
                        "service_operations": ["responses", "completions"],
                    }
                    if kind == "llm"
                    else {}
                ),
            )
            for kind in (
                "llm",
                "image_generation",
                "transcription",
                "speech",
                "embedding",
            )
        )
    local = gateway_config["models"][0]
    local["chat"]["allow"].extend(["tools", "usage", "reasoning_history"])
    gateway_config["remote_models"][0]["allow"].append("reasoning_history")
    gateway_config["clients"]["test"]["allow"].append("reasoning_history")
    gateway_config["aliases"]["base"]["allow"].extend(
        ["tools", "reasoning_history", "usage"]
    )
    gateway_config["aliases"]["mini"]["allow"] = [
        "chat",
        "streaming",
        "tools",
        "usage",
        "reasoning_history",
    ]
    if mode == "profiles":
        example = Path(__file__).parents[1] / "examples" / "gateway-stage.yaml"
        gateway_config.clear()
        gateway_config.update(yaml.safe_load(example.read_text()))
        gateway_config["db_path"] = str(tmp_path / "stage.db")
        for name in load_config(example).gateway_env:
            monkeypatch.setenv(
                name,
                "https://provider.invalid/v1"
                if name == "TOKENPLAN_BASE_URL"
                else "test-" + name,
            )
    if real:
        model = os.getenv("DYNLLM_TEST_PII_MODEL")
        if not model:
            pytest.skip("Set DYNLLM_TEST_PII_MODEL to a dedicated local filter")
        for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.setenv(variable, "1")
        gateway_config["enabled_backends"].append("privacy_filter")
        gateway_config["models"].append(
            dict(
                name="pii",
                path=model,
                backend="privacy_filter",
                model_type="classification",
                vram_mb=0,
            )
        )

    class Observed(list):
        revisions = []
        privacy = []
        tool = CALL["function"]
        offline = False
        hold = False
        cancelled = threading.Event()

    observed = Observed()

    def fixture(body):
        observed.append(body)
        result = any(m["role"] == "tool" for m in body["messages"])
        base = dict(id="chatcmpl-fixture", model=body["model"], created=1)
        usage = dict(prompt_tokens=21, completion_tokens=6, total_tokens=27)
        if not body.get("stream"):
            return dict(
                base,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message={"role": "assistant", "content": "passed"},
                    )
                ],
                usage=usage,
            )
        arguments = observed.tool["arguments"]
        split = len(arguments) // 2
        deltas = (
            [{"role": "assistant", "content": "passed"}]
            if result
            else [
                {"role": "assistant", "reasoning_content": "checking"},
                {
                    "tool_calls": [
                        dict(
                            CALL,
                            index=0,
                            function=dict(observed.tool, arguments=arguments[:split]),
                        )
                    ]
                },
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": arguments[split:]}}
                    ]
                },
            ]
        )
        base["object"] = "chat.completion.chunk"
        frames = [
            dict(base, choices=[dict(index=0, delta=delta, finish_reason=None)])
            for delta in deltas
        ]
        frames += [
            dict(
                base,
                choices=[
                    dict(
                        index=0,
                        delta={},
                        finish_reason="stop" if result else "tool_calls",
                    )
                ],
            ),
            dict(base, choices=[], usage=usage),
        ]
        return (
            b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames)
            + b"data: [DONE]\n\n"
        )

    class Paused(httpx.AsyncByteStream):
        async def __aiter__(self):
            try:
                yield b'data: {"choices":[{"index":0,"delta":{"content":"waiting"}}]}\n\n'
                await asyncio.Event().wait()
            finally:
                observed.cancelled.set()

    def handler(req):
        if observed.hold:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Paused()
            )
        value = fixture(json.loads(req.content))
        if isinstance(value, dict):
            return httpx.Response(200, json=value)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=value
        )

    init = Provider.client
    monkeypatch.setattr(
        Provider, "client", lambda p: init(p, transport=httpx.MockTransport(handler))
    )

    async def stream(request, port, path, body):
        return BackendStream(
            httpx.Response(200, content=fixture(json.loads(body))), AsyncExitStack()
        )

    async def complete(request, port, path, body):
        if mode == "services":
            observed.append(path)
            if path in ("v3/audio/transcriptions", "v3/audio/translations"):
                assert b"transcription" in body
                return JSONResponse({"text": "test"})
            data = json.loads(body)
            if path == "v3/audio/speech":
                return routes.Response(content=b"synthetic", media_type="audio/wav")
            if path == "v3/images/generations":
                return JSONResponse({"created": 1, "data": [{"b64_json": "AAAA"}]})
            if path == "v3/embeddings":
                return JSONResponse(
                    {
                        "object": "list",
                        "model": "embedding",
                        "data": [
                            {"object": "embedding", "embedding": [0.5], "index": 0}
                        ],
                        "usage": {"total_tokens": 1, "prompt_tokens": 1},
                    }
                )
            assert data["model"] == "llm"
            if path == "v3/responses":
                return JSONResponse(
                    {
                        "model": "llm",
                        "id": "resp_one",
                        "object": "response",
                        "error": None,
                        "output": [],
                        "status": "completed",
                    }
                )
            assert path == "v3/completions"
            return JSONResponse(
                {
                    "model": "llm",
                    "id": "cmpl_one",
                    "created": 1,
                    "object": "text_completion",
                    "choices": [{"index": 0, "text": "test", "finish_reason": "stop"}],
                }
            )
        return JSONResponse(fixture(json.loads(body)))

    monkeypatch.setattr(routes, "forward_streaming_request", stream)
    monkeypatch.setattr(routes, "forward_request", complete)
    app = gateway_app()

    @app.get("/search")
    async def search(q: str):
        return {
            "results": [
                {
                    "title": "Local search result",
                    "url": "https://example.invalid",
                    "content": q,
                }
            ]
        }

    class Trace:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope.get("path") == "/v1/catalog" and observed.offline:
                return await JSONResponse({}, status_code=503)(scope, receive, send)
            if scope.get("path") == "/v1/chat/completions":
                observed.privacy.append(dict(scope["headers"]).get(b"x-dynllm-privacy"))
                observed.revisions.append(
                    dict(scope["headers"]).get(b"x-dynllm-revision")
                )
            await self.app(scope, receive, send)

    app.add_middleware(Trace)
    if not real:
        app.state.vram_manager = Mock(
            acquire=AsyncMock(return_value=9100),
            get_port=AsyncMock(return_value=9100),
            decrement_active=AsyncMock(),
        )
        app.state.state_manager = Mock(touch=AsyncMock())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1]) + "/v1"
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                access_log=False,
                ws="none",
                log_config=None,
                loop="asyncio",
                lifespan="on",
                timeout_graceful_shutdown=3,
            )
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.025)
            assert server.started
            yield url, observed
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.parametrize("model", ["mini", "pro"])
def test_direct(loopback, model):
    url, observed = loopback
    with httpx.Client(base_url=url, headers=AUTH, trust_env=False) as client:
        assert client.get("/models/" + model).json()["id"] == model
        for history in (HISTORY[:1], HISTORY):
            data = dict(
                model=model,
                messages=history,
                stream=True,
                store=False,
                tools=[TOOL],
                max_completion_tokens=22,
                stream_options={"include_usage": True},
            )
            reply = client.post("/chat/completions", json=data)
            assert reply.status_code == 200 and reply.text.endswith("data: [DONE]\n\n")
            events = [
                json.loads(line[6:])
                for line in reply.text.splitlines()
                if line.startswith("data: {")
            ]
            assert (
                events[-1]["choices"] == []
                and events[-1]["usage"]["completion_tokens"] == 6
            )
            assert all(
                e["model"] == model and e["id"] == "chatcmpl-fixture" for e in events
            )
            assert observed[-1]["messages"] == history
        assert (
            client.post("/chat/completions", json=data | {"store": True}).status_code
            == 400
        )
        assert len(observed) == 2


@pytest.mark.parametrize("model", ["mini", "pro"])
def test_sdk(loopback, model):
    sdk = pytest.importorskip("openai")
    url, observed = loopback
    with sdk.OpenAI(base_url=url, api_key=KEY) as client:
        assert client.models.retrieve(model).id == model
        assert model in {m.id for m in client.models.list()}
        for history in (HISTORY[:1], HISTORY):
            chunks = list(
                client.chat.completions.create(
                    model=model,
                    messages=history,
                    stream=True,
                    store=False,
                    tools=[TOOL],
                    max_completion_tokens=22,
                    stream_options={"include_usage": True},
                )
            )
            assert chunks[-1].usage.total_tokens == 27 and chunks[-1].choices == []
            assert chunks[-2].choices[0].finish_reason == (
                "tool_calls" if len(history) == 1 else "stop"
            )
            assert observed[-1]["messages"] == history
        result = client.chat.completions.create(
            model=model, messages=HISTORY, max_tokens=20, store=False
        )
        assert result.model == model and result.choices[0].message.content == "passed"
        with pytest.raises(sdk.BadRequestError):
            client.chat.completions.create(model=model, messages=HISTORY, store=True)
        assert len(observed) == 3


def pi_env(tmp_path, url):
    return {
        "HOME": str(tmp_path),
        "PI_CODING_AGENT_DIR": str(tmp_path / "agent"),
        "PI_OFFLINE": "1",
        "PATH": os.environ["PATH"],
        "DYNLLM_URL": url,
        "SEARXNG_URL": url.removesuffix("/v1"),
        "DYNLLM_CLIENT_KEY": KEY,
    }


def run_pi(
    tmp_path,
    url,
    model,
    *,
    adapted=False,
    extension=False,
    tool="read",
    session=None,
    web=None,
):
    executable = os.getenv("DYNLLM_TEST_PI")
    if not executable:
        pytest.skip("Set DYNLLM_TEST_PI to an isolated Pi binary")
    agent = tmp_path / "agent"
    agent.mkdir(exist_ok=True)
    (tmp_path / "log.txt").write_text(TEXT)
    args = [
        executable,
        "--offline",
        "--no-session",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-context-files",
        "--no-approve",
        "--tools",
        "read",
        "--model",
        "dynllm/" + model,
        "--system-prompt",
        "Use read once.",
        "--thinking",
        "off",
    ]
    args[args.index("read")] = tool
    if tool.startswith("mcp__"):
        args.remove("--no-mcp")
        args += ["-e", "builtin:mcp"]
    if session:
        args.remove("--no-session")
        args += ["--session", str(session)]
    if web:
        args += ["-e", web]
    if extension:
        args += ["-e", str(Path(__file__).parents[1] / "pi" / "dynllm.ts")]
    else:
        config = {
            "providers": {
                "dynllm": {
                    "api": "openai-completions",
                    "apiKey": "$DYNLLM_CLIENT_KEY",
                    "baseUrl": url,
                    "models": [
                        {
                            "id": model,
                            "reasoning": False,
                            "contextWindow": 32000,
                            "maxTokens": 512,
                            "compat": {
                                "supportsStore": not adapted,
                                "supportsReasoningEffort": False,
                            },
                        }
                    ],
                }
            }
        }
        (agent / "models.json").write_text(json.dumps(config))
    proc = subprocess.run(
        args + ["-p", "Check the build"],
        capture_output=True,
        timeout=60,
        cwd=tmp_path,
        env=pi_env(tmp_path, url),
        text=True,
    )
    assert proc.returncode == 0 and "passed" in proc.stdout, (
        proc.stderr[-900:],
        proc.stdout[-500:],
    )


@pytest.mark.parametrize("model", ["mini", "pro"])
@pytest.mark.parametrize("adapted", [True, False])
def test_pi_standard(loopback, tmp_path, model, adapted):
    url, observed = loopback
    run_pi(tmp_path, url, model, adapted=adapted)
    assert len(observed) == 2
    assert ("store" in observed[0]) != adapted
    assert observed[1]["messages"][-1]["tool_call_id"] == "call_one"
    assert TEXT in json.dumps(observed[1])


@pytest.mark.parametrize("loopback", [True], indirect=True)
def test_pi_filter(loopback, tmp_path):
    url, observed = loopback
    run_pi(tmp_path, url, "pro")
    assert len(observed) == 2
    assert "alice.smoke" not in json.dumps(
        observed
    ) and "@example.org" not in json.dumps(observed)
    assert "[PII_" in json.dumps(observed[-1]["messages"][-1])


def test_pi_extension(loopback, tmp_path):
    url, observed = loopback
    run_pi(tmp_path, url, "pro", extension=True)
    assert len(observed) == 2
    assert all(observed.revisions)


def test_pi_rpc_refresh(loopback, tmp_path, gateway_config):
    executable = os.getenv("DYNLLM_TEST_PI")
    if not executable:
        pytest.skip("Set DYNLLM_TEST_PI to an isolated Pi binary")
    url, calls = loopback
    (tmp_path / "log.txt").write_text(TEXT)
    args = [
        executable,
        "--offline",
        "--no-session",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-context-files",
        "--no-approve",
        "--tools",
        "read",
        "--model",
        "dynllm/pro",
        "--thinking",
        "off",
        "--mode",
        "rpc",
        "-e",
        str(Path(__file__).parents[1] / "pi" / "dynllm.ts"),
    ]
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=tmp_path,
        env=pi_env(tmp_path, url),
        text=True,
    ) as proc:
        events = queue.Queue()

        def collect():
            for line in proc.stdout:
                events.put(json.loads(line))

        def wait(predicate):
            last = []
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                try:
                    event = events.get(timeout=0.25)
                except queue.Empty:
                    continue
                if predicate(event):
                    return event
                last.append(
                    (
                        event.get("type"),
                        event.get("method"),
                        event.get("message", "")
                        if event.get("type") == "extension_ui_request"
                        else "",
                    )
                )
            pytest.fail(str(last[-8:]))

        def rpc(command, **fields):
            proc.stdin.write(json.dumps({"type": command, **fields}) + "\n")
            proc.stdin.flush()
            result = wait(
                lambda e: e.get("command") == command and e["type"] == "response"
            )
            assert result["success"], result.get("error")
            return result.get("data")

        def models():
            return {
                m["id"]: m
                for m in rpc("get_available_models")["models"]
                if m["provider"] == "dynllm"
            }

        def refresh():
            (tmp_path / "config.yaml").write_text(
                yaml.safe_dump(gateway_config, sort_keys=False)
            )
            response = httpx.post(
                url.removesuffix("/v1") + "/admin/gateway/reload",
                headers={"Authorization": "Bearer management"},
                trust_env=False,
            )
            assert response.status_code == 200
            rpc("prompt", message="/dynllm-refresh")

        threading.Thread(target=collect, daemon=True).start()
        try:
            assert set(models()) == {"pro", "mini", "base"}
            calls.offline = True
            rpc("prompt", message="/dynllm-refresh")
            assert set(models()) == {"pro", "mini", "base"}
            calls.offline = False
            gateway_config["aliases"]["base"]["context_window"] = 40000
            gateway_config["aliases"]["plus"] = {"target": "glm54"}
            gateway_config["clients"]["test"]["aliases"] = ["base", "pro", "plus"]
            gateway_config["remote_models"][0]["upstream_model"] = "another"
            refresh()
            updated = models()
            assert set(updated) == {"pro", "base", "plus"}
            assert updated["base"]["contextWindow"] == 40000
            rpc("prompt", message="first")
            assert not calls
            rpc("prompt", message="/dynllm-accept")
            rpc("prompt", message="/privacy off")
            rpc("prompt", message="second")
            wait(lambda e: e.get("type") == "agent_end")
            assert calls and all(c["model"] == "another" for c in calls)
            assert all(calls.revisions)
            assert calls.privacy[-1] == b"off"
            rpc("prompt", message="/privacy default")
            calls.hold = True
            rpc("prompt", message="test abort")
            wait(lambda e: e.get("type") == "message_update")
            rpc("abort")
            assert calls.cancelled.wait(4)
            assert not rpc("get_state")["isStreaming"]
            calls.hold = False
            rpc("set_model", provider="dynllm", modelId="base")
            rpc("prompt", message="/dynllm-budget 256")
            rpc("prompt", message="test budget")
            wait(lambda e: e.get("type") == "agent_end")
            assert (
                calls[-1]["model"] == "local"
                and calls[-1]["thinking_token_budget"] == 256
            )
            assert calls.privacy[-1] is None
            gateway_config["clients"].pop("test")
            refresh()
            assert not models()
        finally:
            proc.terminate()
            proc.wait(timeout=6)


def test_pi_read_only_and_resume(loopback, tmp_path):
    url, calls = loopback
    path = tmp_path / "session.jsonl"
    run_pi(tmp_path, url, "pro", session=path)
    assert {t["function"]["name"] for t in calls[0]["tools"]} == {"read"}
    assert (tmp_path / "log.txt").read_text() == TEXT
    history = path.read_bytes()
    run_pi(tmp_path, url, "pro", session=path)
    assert path.read_bytes().startswith(history)
    assert any(m["role"] == "tool" for m in calls[-1]["messages"])


def test_pi_edit_with_test(loopback, tmp_path):
    url, calls = loopback
    target = tmp_path / "sum.py"
    target.write_text("answer=3\n")
    calls.tool = {
        "name": "edit",
        "arguments": json.dumps(
            {"path": "sum.py", "oldText": "answer=3", "newText": "answer=2+2"}
        ),
    }
    run_pi(tmp_path, url, "pro", tool="edit")
    assert target.read_text() == "answer=2+2\n"
    subprocess.run(
        [sys.executable, "-I", "-c", "exec(open('sum.py').read()); assert answer == 4"],
        cwd=tmp_path,
        check=True,
        timeout=4,
    )


def test_pi_read_only_mcp(loopback, tmp_path):
    url, calls = loopback
    agent = tmp_path / "agent"
    agent.mkdir()
    mcp = tmp_path / "server.py"
    mcp.write_text("""import json,sys
for line in sys.stdin:
    msg=json.loads(line)
    if 'id' not in msg:
        continue
    res={
        'initialize':dict(protocolVersion=msg.get('params',{}).get('protocolVersion'),capabilities={'tools':{}},serverInfo={'name':'test','version':'1'}),
        'tools/list':{'tools':[{'name':'check','description':'Read','inputSchema':{'type':'object','properties':{}}}]},
        'tools/call':{'content':[{'type':'text','text':'fixture result'}]}
    }
    print(json.dumps({'jsonrpc':'2.0','id':msg['id'],'result':res.get(msg['method'],{})}),flush=True)
""")
    (agent / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "lab": {
                        "exposure": "direct",
                        "command": sys.executable,
                        "args": ["-I", str(mcp)],
                    }
                }
            }
        )
    )
    name = "mcp__lab__check"
    calls.tool = {"name": name, "arguments": "{}"}
    run_pi(tmp_path, url, "pro", tool=name)
    assert {t["function"]["name"] for t in calls[0]["tools"]} == {name}, calls[-1][
        "messages"
    ][-1]
    assert "fixture result" in json.dumps(calls[-1]["messages"][-1])


def test_pi_search(loopback, tmp_path):
    path = os.getenv("DYNLLM_TEST_WEB_SEARCH")
    if not path:
        pytest.skip("Set DYNLLM_TEST_WEB_SEARCH to the Pi web_search extension")
    url, calls = loopback
    calls.tool = {"name": "web_search", "arguments": '{"query":"fixture"}'}
    run_pi(tmp_path, url, "pro", tool="web_search", web=path)
    assert "Local search result" in json.dumps(calls[-1]["messages"][-1])


@pytest.mark.parametrize("loopback", ["services"], indirect=True)
def test_sdk_services(loopback):
    sdk = pytest.importorskip("openai")
    url, calls = loopback
    with sdk.OpenAI(base_url=url, api_key="local-services") as client:
        response = client.responses.create(model="service-llm", input="test")
        assert response.id == "resp_one" and response.model == "service-llm"
        assert (
            client.completions.create(model="service-llm", prompt="test").model
            == "service-llm"
        )
        assert client.embeddings.create(
            model="embedding", input="test", encoding_format="float"
        ).data[0].embedding == [0.5]
        assert (
            client.images.generate(model="image_generation", prompt="test")
            .data[0]
            .b64_json
            == "AAAA"
        )
        assert (
            client.audio.speech.create(
                model="speech", voice="alloy", input="test"
            ).content
            == b"synthetic"
        )
        for endpoint in (client.audio.transcriptions, client.audio.translations):
            assert (
                endpoint.create(
                    model="transcription", file=("sample.wav", b"fixture", "audio/wav")
                ).text
                == "test"
            )
    assert len(calls) == 7


@pytest.mark.parametrize("loopback", ["profiles"], indirect=True)
def test_pi_seven_profiles(loopback, tmp_path):
    executable = os.getenv("DYNLLM_TEST_PI")
    if not executable:
        pytest.skip("Set DYNLLM_TEST_PI to an isolated Pi binary")
    url, calls = loopback
    root = Path(__file__).parents[1]
    settings = (root / "examples" / "pi-settings.json").read_text()
    for name in ["PI_LAPTOP_KEY", "PI_CT110_KEY", "PI_AUTOMATION_KEY"]:
        home = tmp_path / name
        (home / "agent").mkdir(parents=True)
        (home / "agent" / "settings.json").write_text(settings)
        env = pi_env(home, url)
        env["DYNLLM_CLIENT_KEY"] = "test-" + name
        result = subprocess.run(
            [
                executable,
                "--offline",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-context-files",
                "--no-approve",
                "-e",
                str(root / "pi" / "dynllm.ts"),
                "--list-models",
                "dynllm",
            ],
            cwd=home,
            env=env,
            capture_output=True,
            timeout=20,
            text=True,
            check=True,
        )
        for alias in ("nano", "mini", "base", "core", "flash", "pro", "max"):
            assert alias in result.stdout, result.stdout
        assert "minicpm-ocr" not in result.stdout and "test-" not in result.stdout
        assert not (home / "agent" / "models.json").exists()
    assert not calls
