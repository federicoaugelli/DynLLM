"""Gateway policy tests. No HTTP, workers, environment or database required."""

import json

import pytest

from dynllm.core.chat import prepare_chat
from dynllm.core.config import Settings
from dynllm.core.gateway import GatewayError, build_registry


def payload(model="pro", **options):
    return json.dumps(
        {"model": model, "messages": [{"role": "user", "content": "hi"}], **options}
    ).encode()


def test_catalog_is_resolver_policy(gateway_config):
    registry = build_registry(Settings(**gateway_config))
    bot = registry["bot"]
    (metadata,) = bot.catalog("1")["models"]
    assert metadata["id"] == "pro"
    assert metadata["max_output_tokens"] == 512
    assert metadata["defaults"] == {"temperature": 0.2}
    assert not any(metadata["capabilities"].values())
    route, body = prepare_chat(bot, payload())
    assert route.provider == "cloud"
    assert body["model"] == "glm-5.4"
    assert body["temperature"] == 0.2 and body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 512
    for name in ("local", "mini", "glm54", "glm-5.4"):
        with pytest.raises(GatewayError) as error:
            prepare_chat(bot, payload(name))
        assert error.value.status == 404
    other = registry["test"]
    assert other.resolve("mini").target == other.resolve("base").target == "local"
    assert other.resolve("mini").context_window == 32000
    assert other.resolve("base").context_window == 64000
    assert "thinking_budget" not in other.resolve("mini").allow
    assert (
        prepare_chat(other, payload("base", thinking_budget=0))[1][
            "thinking_token_budget"
        ]
        == 0
    )
    assert prepare_chat(other, payload(temperature=0))[1]["temperature"] == 0


@pytest.mark.parametrize(
    ("client", "body", "status"),
    [
        ("bot", payload(stream=True), 403),
        ("bot", payload(tools=[]), 403),
        ("bot", payload(messages=[{"role": "tool", "content": "ok"}]), 403),
        ("bot", payload(reasoning_effort="high"), 403),
        ("bot", payload(max_completion_tokens=513), 400),
        ("test", payload(reasoning_effort="none"), 400),
        ("test", payload(max_tokens=10, max_completion_tokens=1), 400),
        ("test", payload(max_tokens=True), 400),
        ("test", payload(max_tokens=None), 400),
        ("test", payload(extra_body={"model": "other"}), 400),
        ("test", payload(api_key="ignored"), 400),
        ("test", payload("base", thinking_token_budget=5000), 400),
        ("test", payload("mini", thinking_token_budget=1), 403),
        ("test", payload("base", thinking_token_budget=1, thinking_budget=0), 400),
        ("test", b'{"model":"base","model":"pro","messages":[]}', 400),
    ],
)
def test_no_manual_bypass(gateway_config, client, body, status):
    with pytest.raises(GatewayError) as error:
        prepare_chat(build_registry(Settings(**gateway_config))[client], body)
    assert error.value.status == status


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c.update(clients={}),
        lambda c: c["remote_models"][0].update(provider="missing"),
        lambda c: c["remote_models"][0].update(name="local"),
        lambda c: c["remote_models"][0].update(operation="responses"),
        lambda c: c["remote_models"][0].update(allow=["chat", "thinking_budget"]),
        lambda c: c["aliases"].update(local={"target": "glm54"}),
        lambda c: c["aliases"]["pro"].update(target="base"),
        lambda c: c["aliases"]["pro"].update(target="no-model"),
        lambda c: c["aliases"]["pro"].update(privacy="required"),
        lambda c: c["clients"]["bot"].update(aliases=["local"]),
        lambda c: c["aliases"]["pro"].update(defaults={"max_tokens": 513}),
        lambda c: c["aliases"]["pro"].update(max_output_tokens=10, context_window=5),
        lambda c: c.update(preload_models=["pro"]),
    ],
)
def test_invalid_registry(gateway_config, change):
    change(gateway_config)
    with pytest.raises(ValueError):
        build_registry(Settings(**gateway_config))


def test_repeated_yaml_alias_is_rejected(tmp_path):
    from dynllm.core.config import load_config

    config = tmp_path / "duplicate.yaml"
    config.write_text("aliases:\n  pro: {target: local}\n  pro: {target: cloud}\n")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_config(config)


def test_inline_public_names_and_profile_compatibility(gateway_config):
    model = gateway_config["remote_models"][0]
    model["alias"] = "pro"
    del gateway_config["aliases"]["pro"]
    view = build_registry(Settings(**gateway_config))["test"]
    assert set(view.routes) == {"mini", "base", "pro"}
    route, wire = prepare_chat(view, payload())
    assert route.target == "glm54" and wire["model"] == "glm-5.4"
    assert view.resolve("base").target == view.resolve("mini").target == "local"
    with pytest.raises(GatewayError) as error:
        view.resolve("glm54")
    assert error.value.status == 404


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c["remote_models"][0].update(alias="new"),
        lambda c: c["models"][0].update(alias="glm54"),
        lambda c: c["remote_models"].append(
            dict(c["remote_models"][0], name="another", alias="mini")
        ),
        lambda c: c["remote_models"].extend(
            [
                dict(c["remote_models"][0], name="one", alias="same"),
                dict(c["remote_models"][0], name="two", alias="same"),
            ]
        ),
        lambda c: c["remote_models"][0].update(alias=""),
    ],
)
def test_inline_alias_conflicts_are_rejected(gateway_config, change):
    change(gateway_config)
    with pytest.raises(ValueError):
        build_registry(Settings(**gateway_config))


def test_neutral_store(gateway_config):
    view = build_registry(Settings(**gateway_config))["test"]
    _, body = prepare_chat(view, payload(store=False, stream=True, tools=[]))
    assert body["store"] is False


def test_reasoning_levels_and_null_defaults(gateway_config):
    gateway_config["clients"]["test"]["reasoning_efforts"] = ["high"]
    gateway_config["remote_models"][0]["store_false"] = "omit"
    view = build_registry(Settings(**gateway_config))["test"]
    metadata = view.resolve("pro").metadata()
    assert metadata["controls"] == {
        "reasoning_effort": {"type": "enum", "values": ("high",)}
    }
    assert "reasoning_effort" not in metadata["defaults"]
    for effort, status in [("low", 403), ("fake", 400), (0, 400)]:
        with pytest.raises(GatewayError) as error:
            prepare_chat(view, payload(reasoning_effort=effort))
        assert error.value.status == status
    _, wire = prepare_chat(
        view,
        payload(
            store=False,
            temperature=None,
            reasoning_effort=None,
            stream_options=None,
            tools=None,
        ),
    )
    assert "store" not in wire and "tools" not in wire and "stream_options" not in wire
    assert wire["temperature"] == 0.2 and wire["reasoning_effort"] == "low"
    with pytest.raises(GatewayError) as error:
        prepare_chat(
            view,
            payload(
                messages=[
                    {
                        "role": "assistant",
                        "content": "ok",
                        "reasoning_content": "hidden",
                    }
                ]
            ),
        )
    assert error.value.status == 403


def test_staging_profiles():
    from pathlib import Path
    from dynllm.core.config import load_config

    settings = load_config(Path(__file__).parents[1] / "examples/gateway-stage.yaml")
    registry = build_registry(settings)
    for client, view in registry.items():
        assert {m.alias for m in view.routes.values() if m.interactive} == {
            "nano",
            "mini",
            "base",
            "core",
            "flash",
            "pro",
            "max",
        }
        assert view.resolve("mini").target == view.resolve("base").target
        assert view.resolve("pro").filter_required(None)
        for alias, levels in {
            "flash": ("high", "max"),
            "pro": ("low", "high", "max"),
            "max": ("none", "low", "high", "xhigh"),
        }.items():
            metadata = view.resolve(alias).metadata()
            assert metadata["capabilities"]["reasoning_history"]
            if client == "automation":
                assert "reasoning_effort" not in metadata["controls"]
                continue
            assert metadata["capabilities"]["reasoning_efforts"] == levels
            assert metadata["controls"]["reasoning_effort"]["values"] == levels
            for level in levels:
                _, wire = prepare_chat(
                    view, payload(model=alias, reasoning_effort=level)
                )
                assert wire["reasoning_effort"] == level
        assert ("thinking_budget" in view.resolve("core").metadata()["controls"]) == (
            client != "automation"
        )
    assert len(settings.gateway_env) == 7
