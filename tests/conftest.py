from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi import Request

from dynllm.api.remote import Provider
from dynllm.main import create_app


@pytest.fixture
def gateway_config():
    return {
        "enabled_backends": ["neutronstar"],
        "models": [
            {
                "name": "local",
                "backend": "neutronstar",
                "ns_max_seq": 65536,
                "vram_mb": 100,
                "path": "/private/model",
                "chat": {
                    "allow": ["chat", "streaming", "thinking_budget"],
                    "max_thinking_tokens": 4096,
                },
            }
        ],
        "providers": {
            "cloud": {
                "type": "openai_compatible",
                "base_url_env": "CLOUD_URL",
                "api_key_env": "UPSTREAM_KEY",
            }
        },
        "remote_models": [
            {
                "name": "glm54",
                "provider": "cloud",
                "upstream_model": "glm-5.4",
                "context_window": 200000,
                "max_output_tokens": 16384,
                "allow": ["chat", "streaming", "reasoning", "tools", "usage"],
                "reasoning_efforts": ["low", "high"],
                "defaults": {"temperature": 0.1, "reasoning_effort": "low"},
            }
        ],
        "aliases": {
            "pro": {"target": "glm54", "defaults": {"temperature": 0.2}},
            "mini": {
                "target": "local",
                "context_window": 32000,
                "max_output_tokens": 8192,
            },
            "base": {
                "target": "local",
                "context_window": 64000,
                "max_output_tokens": 8192,
                "allow": ["chat", "streaming", "thinking_budget"],
            },
        },
        "clients": {
            "bot": {
                "credential_env": "BOT_KEY",
                "aliases": ["pro"],
                "allow": ["chat"],
                "max_output_tokens": 512,
            },
            "test": {
                "credential_env": "TEST_KEY",
                "aliases": ["pro", "mini", "base"],
                "allow": [
                    "chat",
                    "streaming",
                    "reasoning",
                    "tools",
                    "usage",
                    "thinking_budget",
                ],
            },
        },
    }


@pytest.fixture
def gateway_app(gateway_config, tmp_path, monkeypatch):
    gateway_config["db_path"] = str(tmp_path / "test.db")
    gateway_config["admin_credential_env"] = "ADMIN_KEY"
    gateway_config["local_credential_env"] = "LOCAL_KEY"
    for name, value in {
        "CLOUD_URL": "https://cloud.example.invalid/api/v1/",
        "UPSTREAM_KEY": "provider-only",
        "TEST_KEY": "test-client",
        "BOT_KEY": "automation",
        "LOCAL_KEY": "local-services",
        "ADMIN_KEY": "management",
    }.items():
        monkeypatch.setenv(name, value)

    def app():
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(gateway_config, sort_keys=False))
        return create_app(str(path))

    return app


@pytest.fixture
def upstream(monkeypatch):
    calls = []
    replies = []
    clients = []

    async def handler(request):
        calls.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(request)
        return reply

    # Keep real client initialization, timeouts, pooling semantics and shutdown.
    init = Provider.client

    def connect(self):
        client = init(self, transport=httpx.MockTransport(handler))
        clients.append(client)
        return client

    monkeypatch.setattr(Provider, "client", connect)
    return calls, replies, clients


@pytest.fixture
def local_request():
    def request(vram, state):
        app = SimpleNamespace(
            state=SimpleNamespace(vram_manager=vram, state_manager=state)
        )
        return Request({"type": "http", "method": "POST", "headers": [], "app": app})

    return request
