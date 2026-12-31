"""Gateway generations can drain independently of updates to the catalog."""

import asyncio
import json

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from dynllm.api.remote import Provider
from dynllm.main import run

CHECK = "/admin/gateway/check"
RELOAD = "/admin/gateway/reload"
CHAT = "/v1/chat/completions"
CATALOG = "/v1/catalog"
AUTH = {"Authorization": "Bearer test-client"}
BOT = {"Authorization": "Bearer automation"}
ADMIN = {"Authorization": "Bearer management"}
TURN = {"model": "pro", "messages": [{"role": "user", "content": "Hello"}]}


def save(tmp_path, config):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def test_check_publish_and_revoke(gateway_app, gateway_config, upstream, tmp_path):
    calls, replies, pools = upstream
    app = gateway_app()
    with TestClient(app) as client:
        for path in (CHECK, RELOAD):
            assert client.post(path).status_code == 401
            assert client.post(path, headers=AUTH).status_code == 403
        before = client.get(CATALOG, headers=AUTH)
        pinned = AUTH | {"X-DynLLM-Revision": before.json()["revision"]}
        cached = AUTH | {"If-None-Match": before.headers["etag"]}
        gateway_config["aliases"]["pro"]["defaults"]["temperature"] = 0.6
        gateway_config["models"][0]["chat"]["max_output_tokens"] = 512
        gateway_config["clients"].pop("bot")
        gateway_config["providers"]["second"] = {
            "type": "openai_compatible",
            "api_key_env": "NEW_KEY",
            "base_url_env": "NEW_URL",
        }
        gateway_config["remote_models"].append(
            dict(
                gateway_config["remote_models"][0],
                name="another",
                provider="second",
                alias="extra",
                upstream_model="new-model",
            )
        )
        gateway_config["clients"]["test"]["aliases"].append("extra")
        gateway_config["gateway_env_file"] = "keys.env"
        env = tmp_path / "keys.env"
        env.write_text("NEW_URL=https://new.invalid/v1\nNEW_KEY=new-secret\n")
        save(tmp_path, gateway_config)
        assert client.post(CHECK, headers=ADMIN).json() == {"status": "valid"}
        assert client.get(CATALOG, headers=cached).status_code == 304
        assert client.get(CATALOG, headers=BOT).status_code == 200
        assert len(pools) == 1 and not pools[0].is_closed
        assert client.post(RELOAD, headers=ADMIN).status_code == 200
        assert pools[0].is_closed and len(pools) == 3
        assert client.get(CATALOG, headers=BOT).status_code == 401
        assert client.post(CHAT, headers=pinned, json=TURN).status_code == 409
        assert not calls
        view = client.get(CATALOG, headers=cached).json()
        assert view["revision"] != before.json()["revision"]
        models = {m["id"]: m for m in view["models"]}
        assert models["pro"]["defaults"]["temperature"] == 0.6
        assert models["base"]["max_output_tokens"] == 512
        assert "extra" in models and "another" not in models
        for key in ("new-secret", "rotated"):
            if key == "rotated":
                env.write_text("NEW_URL=https://new.invalid/v1\nNEW_KEY=rotated\n")
                assert client.post(RELOAD, headers=ADMIN).status_code == 200
            replies.append(httpx.Response(200, json={"model": "new-model"}))
            result = client.post(CHAT, json=TURN | {"model": "extra"}, headers=AUTH)
            assert result.json()["model"] == "extra"
            assert calls[-1].url.host == "new.invalid"
            assert calls[-1].headers["authorization"] == "Bearer " + key
            assert json.loads(calls[-1].content)["model"] == "new-model"
        assert {"NEW_KEY", "BOT_KEY"} <= app.state.vram_manager._registry.excluded_env
    assert all(p.is_closed for p in pools)


@pytest.mark.parametrize(
    "fault", ["yaml", "missing", "secret", "registry", "worker", "pool"]
)
def test_failed_update_keeps_entire_generation(
    gateway_app, gateway_config, upstream, tmp_path, monkeypatch, fault
):
    calls, replies, pools = upstream
    app = gateway_app()
    path = tmp_path / "config.yaml"
    with TestClient(app) as client:
        before = client.get(CATALOG, headers=AUTH).json()
        if fault == "yaml":
            path.write_text("clients: [invalid-private-value")
        elif fault == "missing":
            path.unlink()
        elif fault == "secret":
            monkeypatch.setenv("CLOUD_URL", "http://invalid-private-value")
        else:
            if fault == "registry":
                gateway_config["aliases"]["pro"]["target"] = "invalid-private-value"
            elif fault == "worker":
                gateway_config["models"][0]["path"] = "/new/path"
            else:
                gateway_config["providers"]["second"] = gateway_config["providers"][
                    "cloud"
                ].copy()
                init = Provider.client

                def fail_second(provider):
                    if len(pools) == 2:
                        raise ValueError("invalid-private-value")
                    return init(provider)

                monkeypatch.setattr(Provider, "client", fail_second)
            save(tmp_path, gateway_config)
        response = client.post(RELOAD, headers=ADMIN)
        assert response.status_code == {"worker": 409, "pool": 503}.get(fault, 400)
        assert "invalid-private-value" not in response.text
        assert client.get(CATALOG, headers=AUTH).json() == before
        if fault == "pool":
            assert pools[1].is_closed
        assert not pools[0].is_closed
        replies.append(httpx.Response(200, json={"model": "glm-5.4"}))
        assert client.post(CHAT, headers=AUTH, json=TURN).status_code == 200
        assert len(calls) == 1 and calls[0].url.host == "cloud.example.invalid"


def test_retired_local_alias_cannot_silently_move_to_cloud(
    gateway_app, gateway_config, upstream, tmp_path
):
    with TestClient(gateway_app()) as client:
        gateway_config["aliases"].pop("mini")
        gateway_config["clients"]["test"]["aliases"].remove("mini")
        save(tmp_path, gateway_config)
        assert client.post(RELOAD, headers=ADMIN).status_code == 200
        gateway_config["aliases"]["mini"] = {"target": "glm54"}
        gateway_config["clients"]["test"]["aliases"].append("mini")
        save(tmp_path, gateway_config)
        for path in (CHECK, RELOAD):
            result = client.post(path, headers=ADMIN)
            assert result.status_code == 409
            assert result.json()["error"]["code"] == "local_alias_conflict"
        assert (
            client.post(CHAT, headers=AUTH, json=TURN | {"model": "mini"}).status_code
            == 404
        )
        assert not upstream[0]


@pytest.mark.asyncio
async def test_reload_during_stream(
    gateway_app, gateway_config, upstream, tmp_path, monkeypatch
):
    first, resume = asyncio.Event(), asyncio.Event()

    class HeldStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"model":"old","choices":[{"delta":{"content":"hi"}}]}\n\n'
            first.set()
            await resume.wait()
            yield b"data: [DONE]\n\n"

    calls, replies, pools = upstream
    replies.extend(
        [
            httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=HeldStream()
            ),
            httpx.Response(200, json={"model": "new"}),
        ]
    )
    app = gateway_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        revision = (await client.get(CATALOG, headers=AUTH)).json()["revision"]
        stream = asyncio.create_task(
            client.post(CHAT, headers=AUTH, json=TURN | {"stream": True})
        )
        try:
            await asyncio.wait_for(first.wait(), 3)
            gateway_config["remote_models"][0]["upstream_model"] = "new"
            monkeypatch.setenv("UPSTREAM_KEY", "changed")
            save(tmp_path, gateway_config)
            assert (await client.post(RELOAD, headers=ADMIN)).status_code == 200
            assert (await client.post(CHAT, json=TURN, headers=AUTH)).status_code == 200
            assert [json.loads(c.content)["model"] for c in calls] == ["glm-5.4", "new"]
            assert [c.headers["authorization"] for c in calls] == [
                "Bearer provider-only",
                "Bearer changed",
            ]
            assert not pools[0].is_closed
        finally:
            resume.set()
            old = await asyncio.wait_for(stream, 3)
        assert old.text.endswith("data: [DONE]\n\n") and '"pro"' in old.text
        assert pools[0].is_closed and not pools[1].is_closed
        detail = "/v1/metrics/" + old.headers["x-request-id"]
        assert (await client.get(detail, headers=AUTH)).json()["revision"] == revision
        assert (await client.get(detail, headers=BOT)).status_code == 404
        monkeypatch.setenv("TEST_KEY", "new-client")
        monkeypatch.setenv("ADMIN_KEY", "new-admin")
        assert (await client.post(RELOAD, headers=ADMIN)).status_code == 200
        assert (await client.post(RELOAD, headers=ADMIN)).status_code == 401
        assert (await client.get(CATALOG, headers=AUTH)).status_code == 401
        rotated = {"Authorization": "Bearer new-client"}
        assert (await client.get(detail, headers=rotated)).status_code == 404
    assert all(p.is_closed for p in pools)


def test_cli_check_only(gateway_app, gateway_config, monkeypatch, tmp_path, capsys):
    save(tmp_path, gateway_config)
    monkeypatch.setenv("DYNLLM_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setattr("sys.argv", ["dynllm", "--check-config"])
    run()
    assert "valid" in capsys.readouterr().out
    assert not (tmp_path / "test.db").exists()
    monkeypatch.setenv("UPSTREAM_KEY", "private bad value")
    with pytest.raises(SystemExit) as exc:
        run()
    assert exc.value.code != 0
    assert "private bad value" not in capsys.readouterr().err


def test_local_name_reserved_across_cloud_only_restart(
    gateway_app, gateway_config, upstream
):
    with TestClient(gateway_app()) as client:
        assert client.get("/v1/models/mini", headers=AUTH).status_code == 200
    gateway_config["models"] = []
    gateway_config["aliases"] = {
        "mini": {"target": "glm54"},
        "pro": {"target": "glm54"},
    }
    gateway_config["clients"]["test"]["aliases"] = ["mini", "pro"]
    from dynllm.core.gateway import GatewayError

    with pytest.raises(GatewayError, match="fresh alias"):
        with TestClient(gateway_app()):
            pytest.fail("Historical local alias was published")
    assert not upstream[0] and all(c.is_closed for c in upstream[2])
